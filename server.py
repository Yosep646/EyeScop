import argparse,os,time
from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from PIL import Image
import numpy as np
import gradio as gr
from eyescope_engine import NAMES,sample,analyze_2d,inspect,export,yolo_detect
from matplotlib.figure import Figure
from volume3d import relief, stack
from grid_detector import detect as grid_detect
from blood_yolo import detect as blood_detect, MODEL as BLOOD_MODEL
from eyescope_engine import ROOT, LOCK
import importlib.util

def available_engines():
 choices=['Segmentación microscópica (experimental)','Detector ligero tipo YOLO (sintético)']
 if BLOOD_MODEL.is_file():choices.append('YOLOv8 oficial · Sangre (BCCD)')
 if (ROOT/'weights'/'cells.pt').is_file() and importlib.util.find_spec('ultralytics'):choices.append('YOLO oficial (pesos propios)')
 return choices

def fit_image(im,limit=384):
 if im is None:return None
 p=Image.fromarray(np.asarray(im)).convert('RGB');p.thumbnail((limit,limit));return np.array(p)

def segment_frame(im):
 a=fit_image(im)
 if a is None:raise ValueError('Carga una micrografía o captura un fotograma.')
 return analyze_2d(a,source='Imagen externa (sin validar)')

TYPE_NAMES={'epithelial':'Epitelial','muscle':'Muscular','blood':'Sanguínea','neural':'Nerviosa','epidermis':'Epidermis vegetal','stomata':'Estomas','chloroplast-rich':'Tejido rico en cloroplastos','root':'Raíz vegetal'}
def field_type(name,score):
 name=str(name)
 if '/' not in name or score<.7:return 'No determinada','Tipo incierto'
 family,key=[v.strip() for v in name.split('/',1)]
 key=key.removesuffix('-like')
 return {'Animal':'Animal','Plant':'Vegetal'}.get(family,'No determinada'),TYPE_NAMES.get(key,key)
def field_prediction(im):
 from eyescope_engine import CLASSIFIER
 from lab import classify
 a=fit_image(im,128)
 if a is None:return 'No determinado','Tipo incierto',None
 gray=np.asarray(Image.fromarray(a).convert('L'),dtype=np.float32)/255
 if min(gray.shape)<8 or gray.std()<.025:return 'No determinado','Tipo incierto',None
 with LOCK:name,scores=classify(gray,CLASSIFIER)
 score=float(scores.max());family,kind=field_type(name,score)
 return family,kind,score
def classify_rows(im,rows):
 family,kind,score=field_prediction(im)
 label=f'{family} / {kind} (contexto del campo)' if score is not None and score>=.7 and family!='No determinada' else 'Tipo individual no determinado'
 result=[[r[0],label,r[2],*r[3:]] for r in rows]
 return result,f"**Grupo biológico sugerido:** {family} · **Tipo probable del campo:** {kind} · **Puntuación del campo:** "+(f'{score:.1%}' if score is not None else 'No disponible')+". Las filas muestran la hipótesis del campo, no una clasificación individual. Modelo sintético no validado en imágenes reales."
def segment_boxes(im,conf):
 from PIL import ImageDraw
 r=segment_frame(im);pic=Image.fromarray(r['overlay']);d=ImageDraw.Draw(pic);rows=[]
 for row in r['report']['cells']:
  if row['score']<conf:continue
  y,x=np.where(r['labels']==row['id'])
  if not len(x):continue
  b=[int(x.min()),int(y.min()),int(x.max()),int(y.max())];d.rectangle(b,outline='#48e8ba',width=1);d.text((b[0],max(0,b[1]-10)),str(row['id']),fill='#48e8ba');rows.append([row['id'],'Célula candidata',round(row['score'],3),*b])
 return np.array(pic),rows,f"{len(rows)} candidatos · {r['report']['elapsed_ms']:.0f} ms · Segmentación experimental (no YOLO; sin validación real)."


def volume_call(fn,*args):
 try:return fn(*args)
 except Exception as e:raise gr.Error(str(e)) from e
CSS=".gradio-container{background:#08121e!important;max-width:none!important;padding:14px!important;color:#e9f4fa!important} #brand h1{font-size:32px;color:#eaf6ff} #brand strong{color:#48e8ba} .panel{background:#101e2c!important;border:1px solid #294352!important;border-radius:12px!important;padding:12px!important} #run{background:#48e8ba!important;color:#071921!important;font-weight:700}"
CSS += """ #guide2d{padding:12px 16px;background:#112635;border:1px solid #294352;border-radius:12px} #workspace2d{align-items:flex-start;gap:12px} #workspace2d .panel{background:#101e2c!important;border-radius:14px!important;padding:14px!important} #summary2d{padding:12px;background:#0b1723;border:1px solid #30544d;border-radius:10px} #run{min-height:48px!important;box-shadow:0 4px 18px #48e8ba20} #workspace2d h3{font-size:15px!important;color:#9fe7d6!important} @media(max-width:800px){#workspace2d{flex-direction:column!important} #workspace2d > div{width:100%!important;min-width:0!important}} """
CSS += " #classification-live{padding:16px;background:#102938;border:1px solid #387467;border-radius:12px;line-height:1.65} "
THEME=gr.themes.Base(primary_hue='emerald',neutral_hue='slate').set(body_background_fill='#08121e',body_background_fill_dark='#08121e',body_text_color='#e9f4fa',body_text_color_dark='#e9f4fa',block_background_fill='#101e2c',block_background_fill_dark='#101e2c',input_background_fill='#152b3b',input_background_fill_dark='#152b3b')
HEADERS=['ID','X','Y','Área px²','Perímetro px','Circularidad','Excentricidad','Puntuación']
def run(im,th,op,scale,source,blur,illum,noise):
 try:r=analyze_2d(im,th,op,scale,source,blur,illum,noise)
 except Exception as e:raise gr.Error(str(e)) from e
 rep=r['report'];rows=rep['cells'];table=[[x[k] for k in ['id','x','y','area_px','perimeter_px','circularity','eccentricity','score']] for x in rows]
 f=Figure(figsize=(3.6,2.2),facecolor='#101e2c');ax=f.subplots();ax.set_facecolor('#101e2c');ax.hist([x['area_px'] for x in rows],bins=12,color='#48e8ba');ax.set_xlabel('Área (px²)',color='#c1d3df');ax.tick_params(colors='#c1d3df');f.tight_layout()
 c,j=export(r);summary=f"### {rep['classification']}\n**{len(rows)}** células candidatas · **{len(rep['nuclei'])}** núcleos candidatos\n\nPuntuación: {rep['score']:.1%} · {rep['elapsed_ms']:.0f} ms\n\n{source} · Modelo entrenado con datos sintéticos"
 return r['overlay'],r['heat'],r['model2d'],summary,table,f,r,c,j,None,'Selecciona una célula.'
def pick(r,evt:gr.SelectData):return inspect(r,*evt.index[:2])
def live(im,conf,iou,engine):
 try:
  if engine=='Segmentación microscópica (experimental)':
   a,b,c=segment_boxes(im,conf);b,desc=classify_rows(im,b);return a,b,desc+'\n\n'+c
  if engine=='YOLOv8 oficial · Sangre (BCCD)':
   a,b,c=blood_detect(im,conf,iou)
   from collections import Counter
   counts=Counter(row[1] for row in b)
   desc='**Familia:** Animal / tejido sanguíneo (modelo específico). **Tipos detectados:** '+', '.join(f'{k}: {v}' for k,v in counts.items()) if counts else '**Familia y tipo:** no determinados; ninguna detección sanguínea supera el umbral.'
   return a,b,desc+'\n\n'+c
  if engine=='YOLO oficial (pesos propios)':return yolo_detect(im,conf,iou)
  with LOCK:a,b,c=grid_detect(im,conf,iou)
  b,desc=classify_rows(im,b);return a,b,desc+'\n\n'+c
 except (ValueError,RuntimeError,ImportError,OSError) as e:raise gr.Error(str(e)) from e
def snapshot(im):
 if im is None:raise gr.Error('Primero carga una imagen o captura un fotograma.')
 a=Image.fromarray(np.asarray(im)).convert('RGB');a.thumbnail((512,512))
 return np.array(a),'Imagen externa (sin validar)'
def video_detect(path,conf,iou,engine):
 import cv2
 if not path:raise gr.Error('Selecciona un video.')
 cap=cv2.VideoCapture(path)
 try:
  if not cap.isOpened():raise gr.Error('No se pudo abrir el video.')
  fps=max(1,cap.get(cv2.CAP_PROP_FPS));stride=max(1,int(fps/3));n=0;start=time.monotonic()
  while n<1800 and time.monotonic()-start<90:
   ok,frame=cap.read()
   if not ok:break
   n+=1
   if n%stride!=1%stride:continue
   a=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB));a.thumbnail((640,640));im=np.array(a)
   out,rows,info=live(im,conf,iou,engine)
   yield out,rows,info+f' · video {n/fps:.1f} s',im
 finally:cap.release()
with gr.Blocks(title='EyeScope | Biological Research Studio',delete_cache=(3600,3600)) as app:
 gr.Markdown('# ◉ EyeScope **AI**\nBiological Research Studio · Laboratorio científico · Integración 2D/3D v2',elem_id='brand')
 state=gr.State(None,time_to_live=1800)
 with gr.Tabs() as main_tabs:
  with gr.Tab('Microscopía 2D',id='microscopy2d'):
   gr.Markdown('## Estación de análisis microscópico\n**01** Elige una muestra o importa una micrografía  ·  **02** Analiza  ·  **03** Explora los resultados',elem_id='guide2d')
   with gr.Row(elem_id='workspace2d'):
    with gr.Column(scale=1,min_width=235,elem_classes='panel'):
     gr.Markdown('### 01 / Fuente')
     kind=gr.Dropdown(NAMES,value=NAMES[4],label='Muestra de demostración')
     gen=gr.Button('Generar muestra y analizar',variant='secondary')
     image=gr.Image(value=sample(NAMES[4],41000),type='numpy',height=190,label='Importar micrografía',sources=['upload','clipboard'])
     source=gr.Radio(['Simulación','Imagen externa (sin validar)'],value='Simulación',label='Origen',interactive=False)
     go=gr.Button('▶ Analizar imagen',elem_id='run',variant='primary')
     auto2=gr.Checkbox(True,label='Analizar al importar')
     with gr.Accordion('Ajustes avanzados',open=False):
      seed=gr.Number(value=41000,precision=0,label='Semilla de simulación')
      th=gr.Slider(.2,.95,.5,label='Umbral nuclear')
      op=gr.Slider(0,1,.2,label='Opacidad de máscara')
      scale=gr.Number(0,minimum=0,label='µm/píxel (0 = sin calibrar)')
      blur=gr.Slider(0,3,0,label='Desenfoque simulado')
      illum=gr.Slider(.3,1.5,1,label='Iluminación')
      noise=gr.Slider(0,.15,0,label='Ruido simulado')
     gr.Markdown('Modelo experimental entrenado con datos sintéticos. No usar para diagnóstico.')
    with gr.Column(scale=3,min_width=360,elem_classes='panel'):
     gr.Markdown('### 02 / Visor de resultados')
     with gr.Tabs(selected='overlay2') as views2:
      with gr.Tab('Detección',id='overlay2'):
       overlay=gr.Image(height=460,label='Contornos y núcleos · pulsa una célula',interactive=False)
      with gr.Tab('Modelo 2D',id='model2'):
       model2d=gr.Image(height=460,label='Mapa de instancias · pulsa una célula',interactive=False)
      with gr.Tab('Mapa nuclear',id='heat2'):
       heat=gr.Image(height=460,label='Puntuación nuclear',interactive=False)
     with gr.Accordion('Tabla de mediciones celulares',open=False):
      table=gr.Dataframe(headers=HEADERS,interactive=False,label='Resultados celulares')
    with gr.Column(scale=1,min_width=245,elem_classes='panel'):
     gr.Markdown('### 03 / Inspector científico')
     summary=gr.Markdown('Selecciona una imagen para iniciar.',elem_id='summary2d')
     crop=gr.Image(height=150,label='Célula seleccionada',interactive=False)
     detail=gr.Markdown('Pulsa una célula en el visor.')
     with gr.Accordion('Estadísticas y exportación',open=False):
      plot=gr.Plot(label='Distribución de áreas')
      csvfile=gr.File(label='Descargar CSV')
      jsonfile=gr.File(label='Descargar JSON')
   ins2=[image,th,op,scale,source,blur,illum,noise]
   outs2=[overlay,heat,model2d,summary,table,plot,state,csvfile,jsonfile,crop,detail]
   def safe_run2(*args):
    if args[0] is None:return None,None,None,'Carga una micrografía.',[],None,None,None,None,None,'Sin selección.'
    try:return run(*args)
    except Exception as exc:return None,None,None,'No se pudo analizar: '+str(exc),[],None,None,None,None,None,'Sin selección.'
   def auto_run2(im,t,o,sc,src,b,l,n,auto):
    if not auto:return (None,None,None,'Imagen lista. Pulsa Analizar imagen.',[],None,None,None,None,None,'Sin selección.')
    return safe_run2(im,t,o,sc,src,b,l,n)
   go.click(safe_run2,ins2,outs2,api_name='detect')
   gen.click(lambda k,s:(sample(k,int(s)),'Simulación'),[kind,seed],[image,source]).then(safe_run2,ins2,outs2)
   image.upload(lambda:'Imagen externa (sin validar)',None,source).then(auto_run2,[*ins2,auto2],outs2)
   app.load(safe_run2,ins2,outs2,api_name=False)
   overlay.select(pick,state,[crop,detail]);model2d.select(pick,state,[crop,detail])
  with gr.Tab('Detección AI · Imagen / Cámara / Video',id='detection'):
   gr.Markdown('## Detección de imágenes y video\nCarga una micrografía o activa la cámara. YOLOv8 BCCD detecta tres clases sanguíneas cuando su entrenamiento esté publicado. El detector ligero alternativo se entrena con datos sintéticos. Los modelos vegetales reales siguen pendientes. Solo usa material no sensible.')
   last_frame=gr.State(None,time_to_live=1800)
   with gr.Row():
    with gr.Column(scale=1,elem_classes='panel'):
     engine=gr.Radio(available_engines(),value=available_engines()[0],label='Motor disponible')
     gr.Markdown('**YOLO sanguíneo:** '+('pesos disponibles; solo frotis de sangre.' if BLOOD_MODEL.is_file() else 'entrenamiento pendiente; opción oculta hasta disponer de pesos.'))
     conf=gr.Slider(.1,.95,.35,label='Umbral de puntuación');iou=gr.Slider(.1,.9,.5,label='IoU / NMS')
     auto=gr.Checkbox(True,label='Detectar automáticamente al importar')
     enabled=gr.Checkbox(False,label='Inferencia continua',visible=False)
     camera_on=gr.Button('▶ Activar cámara',variant='primary');camera_off=gr.Button('■ Detener cámara');camera_status=gr.Markdown('**Cámara desactivada** · Ningún fotograma enviado.')
     detect=gr.Button('Detectar imagen',variant='primary')
     send=gr.Button('Analizar y abrir laboratorio 2D')
     send3=gr.Button('Generar modelo 3D de la imagen',variant='primary')
     gr.Markdown('[Abrir atlas anatómico 3D](/virtual-lab?cell=onion) · Modelos educativos, sin necesidad de imagen.')
     sendinfo=gr.Markdown('Importa una micrografía o captura un fotograma. Puedes generar el modelo 3D directamente.')
    with gr.Column(scale=2,elem_classes='panel'):
     with gr.Tabs() as sources_tabs:
      with gr.Tab('Importar imagen',id='image'):
       file=gr.Image(sources=['upload','clipboard'],type='numpy',height=380,label='Arrastra o pega una imagen microscópica')
      with gr.Tab('Cámara en vivo',id='camera'):
       cam=gr.Image(sources=['webcam'],streaming=True,type='numpy',height=380,label='Cámara de la laptop · pulsa el icono de cámara y autoriza el acceso',visible=False)
      with gr.Tab('Video'):
       video=gr.Video(sources=['upload'],label='Cargar video microscópico');play=gr.Button('Procesar video');stop=gr.Button('Detener video')
    with gr.Column(scale=2,elem_classes='panel'):
     out=gr.Image(height=430,label='Resultado de detección',interactive=False)
     gr.Markdown('### Identificación biológica')
     info=gr.Markdown('Selecciona una fuente para consultar familia, tipo y resultados.',elem_id='classification-live')
   camera_on.click(lambda:(True,gr.update(visible=True),gr.update(selected='camera'),'**Cámara habilitada** · Pulsa el icono del visor y acepta el permiso del navegador.'),None,[enabled,cam,sources_tabs,camera_status],queue=False)
   camera_off.click(lambda:(False,gr.update(value=None,visible=False),'**Detección detenida** · Cierra también la captura con el control del visor si el navegador mantiene el permiso.'),None,[enabled,cam,camera_status],queue=False)
   boxes=gr.Dataframe(headers=['ID','Tipo biológico / contexto','Puntuación de detección','X1','Y1','X2','Y2'],interactive=False,label='Resultados: tipo individual YOLO o contexto experimental del campo')
   def frame(im,c,i,e):
    if im is None:return None,[],'Carga una imagen o captura un fotograma.',None
    try:
     a,b,d=live(im,c,i,e);return a,b,d,im
    except Exception as exc:
     return fit_image(im,640),[],'No se pudo ejecutar el motor: '+str(exc),im
   def auto_frame(im,c,i,e,on):
    if im is None or not on:return gr.skip(),gr.skip(),gr.skip(),gr.skip()
    return frame(im,c,i,e)
   def stream(im,c,i,e,on):
    if not on or im is None:return gr.skip(),gr.skip(),gr.skip(),gr.skip(),gr.skip()
    a,b,d,f=frame(im,c,i,e);return a,b,d,f,'**Cámara transmitiendo** · Fotograma procesado: '+time.strftime('%H:%M:%S')
   detect.click(frame,[file,conf,iou,engine],[out,boxes,info,last_frame],api_name='yolo')
   file.change(auto_frame,[file,conf,iou,engine,auto],[out,boxes,info,last_frame])
   cam.stream(stream,[cam,conf,iou,engine,enabled],[out,boxes,info,last_frame,camera_status],stream_every=.5,time_limit=60,concurrency_limit=1)
   job=play.click(video_detect,[video,conf,iou,engine],[out,boxes,info,last_frame],concurrency_limit=1)
   stop.click(lambda:None,None,None,cancels=[job],queue=False)
   def send_frame(im,uploaded):
    im=im if im is not None else uploaded
    if im is None:return gr.skip(),gr.skip(),'Primero importa una imagen o captura un fotograma.',*[gr.skip()]*11,gr.skip()
    a,b=snapshot(im);result=safe_run2(a,.5,.2,0,b,0,1,0)
    return a,b,'Análisis 2D preparado.',*result,gr.update(selected='microscopy2d')
   send.click(send_frame,[last_frame,file],[image,source,sendinfo,overlay,heat,model2d,summary,table,plot,state,csvfile,jsonfile,crop,detail,main_tabs])
  with gr.Tab('Laboratorio virtual 3D',id='virtual3d'):
   gr.Markdown('## Microscopio interactivo y atlas celular\nModelos anatómicos educativos listos para explorar, sin necesidad de cargar una imagen. Para reconstruir una detección utiliza la pestaña Reconstrucción neuronal 3D.')
   gr.HTML('<div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:10px"><a href="/virtual-lab?cell=onion" target="_blank">Célula vegetal 3D</a> · <a href="/virtual-lab?cell=cheek" target="_blank">Célula animal 3D</a> · <a href="/virtual-lab?cell=rbc" target="_blank">Eritrocito 3D</a></div>')
   gr.HTML('<a href="/virtual-lab" target="_blank" rel="noopener" style="display:inline-block;padding:12px 20px;border-radius:8px;background:#48e8ba;color:#08231d;font-weight:700;text-decoration:none;margin-bottom:10px">Abrir laboratorio 3D en pantalla completa ↗</a><iframe src="/virtual-lab" title="EyeScope laboratorio virtual 3D" style="width:100%;height:82vh;min-height:600px;border:1px solid #294352;border-radius:10px" allowfullscreen loading="lazy"></iframe>')
  with gr.Tab('Reconstrucción neuronal 3D',id='neural3d'):
   gr.Markdown('## Reconstrucción y exploración tridimensional\nGenera geometría a partir de la última detección 2D o importa un volumen TIFF. El relieve 2D es una aproximación, no profundidad observada.')
   with gr.Row():
    with gr.Column(scale=1,min_width=220,elem_classes='panel'):
     gr.Markdown('### Relieve de detección')
     direct3=gr.Image(sources=['upload','clipboard'],type='numpy',height=180,label='Imagen directa para 3D (opcional)')
     input3=gr.Radio(['Último fotograma de detección','Imagen directa 3D','Análisis 2D actual','Muestra de demostración'],value='Muestra de demostración',label='Fuente del modelo')
     cell3=gr.Number(value=0,precision=0,minimum=0,label='ID celular (0 = todas)')
     depth3=gr.Slider(3,40,12,step=1,label='Altura artificial (px)')
     alpha3=gr.Slider(.2,1,.85,label='Opacidad')
     make3=gr.Button('Generar modelo 3D',variant='primary')
     gr.Markdown('### Volumen microscópico')
     zfile=gr.File(file_types=['.tif','.tiff'],type='filepath',label='Z-stack TIFF monocanal')
     xy3=gr.Number(value=1,minimum=.00001,label='Calibración XY µm/píxel')
     z3=gr.Number(value=1,minimum=.00001,label='Separación Z µm')
     makez=gr.Button('Segmentar volumen TIFF')
    with gr.Column(scale=3,elem_classes='panel'):
     view3=gr.Plot(label='Visor 3D · rotar, acercar y desplazar')
     status3=gr.Markdown('Elige una fuente y genera el modelo. No necesitas pasar antes por el laboratorio 2D si ya importaste una imagen en Detección AI.')
     with gr.Row():
      obj3=gr.File(label='Exportar OBJ')
      ply3=gr.File(label='Exportar PLY')
   def generate3(r,last,direct,choice,i,h,o):
    try:
     if choice=='Muestra de demostración':r=analyze_2d(sample(NAMES[4],41000))
     elif choice=='Imagen directa 3D':r=segment_frame(direct)
     elif choice=='Último fotograma de detección':
      if last is None:return None,'Carga una imagen en Detección AI o elige Imagen directa 3D / Muestra de demostración.',None,None
      r=segment_frame(last)
     elif r is None:return None,'Ejecuta análisis 2D o elige otra fuente.',None,None
     if not r['report']['cells']:return None,'No se encontraron máscaras celulares. Prueba otra micrografía; no se generará geometría inventada.',None,None
     labels=r['labels'];rows=r['report']['cells'];note=''
     if not i and len(rows)>80:
      rows=sorted(rows,key=lambda x:x['area_px'],reverse=True)[:80];r={**r,'report':{**r['report'],'cells':rows}};note=' · Se muestran las 80 instancias mayores.'
     fig,msg,obj,ply=relief(r,i,h,o);return fig,msg+note,obj,ply
    except Exception as exc:return None,'No se generó el modelo: '+str(exc),None,None
   make3.click(generate3,[state,last_frame,direct3,input3,cell3,depth3,alpha3],[view3,status3,obj3,ply3],api_name='volume3d')
   def detection_to_3d(last,uploaded,h,o):
    im=last if last is not None else uploaded
    if im is None:return 'Importa primero una micrografía o captura un fotograma.',*[gr.skip()]*8
    try:
     a,src=snapshot(im);r=segment_frame(a)
     fig,msg,obj,ply=generate3(r,None,None,'Análisis 2D actual',0,h,o)
     if fig is None:return msg,*[gr.skip()]*8
     return 'Modelo generado. Abriendo visor 3D.',r,a,'Análisis 2D actual',fig,msg,obj,ply,gr.update(selected='neural3d')
    except Exception as exc:return 'No se pudo generar el modelo: '+str(exc),*[gr.skip()]*8
   send3.click(detection_to_3d,[last_frame,file,depth3,alpha3],[sendinfo,state,direct3,input3,view3,status3,obj3,ply3,main_tabs])
   direct3.upload(lambda: 'Imagen directa 3D',None,input3,queue=False)
   def initial_geometry():return generate3(None,None,None,'Muestra de demostración',0,12,.85)
   demo3=gr.Button('Abrir demostración 3D',variant='secondary')
   demo3.click(initial_geometry,None,[view3,status3,obj3,ply3])
   def stack_safe(p,x,z,o):
    try:return stack(p,x,z,o)
    except Exception as exc:return None,'No se generó el volumen: '+str(exc),None,None
   makez.click(stack_safe,[zfile,xy3,z3,alpha3],[view3,status3,obj3,ply3],api_name='stack3d')
  with gr.Tab('Información'):
   gr.Markdown('## Trazabilidad\nModelos regenerados durante compilación con datos sintéticos. No hay validación experimental. El detector ligero tipo YOLO usa entrenamiento sintético; YOLO oficial requiere pesos especializados. Utiliza únicamente imágenes de investigación no sensibles.')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=int(os.getenv('PORT','7860')));p.add_argument('--host',default='127.0.0.1');args=p.parse_args()
 import uvicorn
 web=FastAPI()
 @web.get('/virtual-lab',response_class=HTMLResponse)
 def virtual_lab(cell: str = ''):
  html=(Path(__file__).resolve().parent/'virtual_lab.html').read_text(encoding='utf-8')
  if cell in {'rbc','wbc','plt','onion','cheek','para'}:
   html=html.replace('init();\n</script>', 'init();openModel('+repr(cell)+');\n</script>')
  return HTMLResponse(html)
 app.queue(default_concurrency_limit=1,max_size=8)
 web=gr.mount_gradio_app(web,app,path='/',theme=THEME,css=CSS,max_file_size='12mb')
 uvicorn.run(web,host=args.host,port=args.port)
