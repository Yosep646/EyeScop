import argparse,os
import gradio as gr
from eyescope_engine import NAMES,sample,analyze_2d,inspect,export,yolo_detect
from matplotlib.figure import Figure
from volume3d import relief, stack

def volume_call(fn,*args):
 try:return fn(*args)
 except Exception as e:raise gr.Error(str(e)) from e
CSS=".gradio-container{background:#08121e!important;max-width:none!important;padding:14px!important;color:#e9f4fa!important} #brand h1{font-size:32px;color:#eaf6ff} #brand strong{color:#48e8ba} .panel{background:#101e2c!important;border:1px solid #294352!important;border-radius:12px!important;padding:12px!important} #run{background:#48e8ba!important;color:#071921!important;font-weight:700}"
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
def live(im,conf,iou):
 try:return yolo_detect(im,conf,iou)
 except (ValueError,RuntimeError,ImportError) as e:raise gr.Error(str(e)) from e
with gr.Blocks(title='EyeScope | Biological Research Studio',delete_cache=(3600,3600)) as app:
 gr.Markdown('# ◉ EyeScope **AI**\nBiological Research Studio / Laboratorio científico · CPU · Prototipo de investigación',elem_id='brand')
 state=gr.State(None,time_to_live=1800)
 with gr.Tabs():
  with gr.Tab('Microscopía y modelado 2D'):
   with gr.Row():
    with gr.Column(scale=1,min_width=200,elem_classes='panel'):
     gr.Markdown('### Explorador de muestras')
     kind=gr.Dropdown(NAMES,value=NAMES[4],label='Categoría simulada');seed=gr.Number(value=41000,precision=0,label='Semilla');gen=gr.Button('Nueva muestra')
     source=gr.Radio(['Simulación','Imagen externa (sin validar)'],value='Simulación',label='Origen')
     gr.Markdown('### Control microscópico')
     th=gr.Slider(.2,.95,.5,label='Umbral nuclear');op=gr.Slider(0,1,.2,label='Opacidad de máscara');scale=gr.Number(0,minimum=0,label='µm/píxel (0 sin calibrar)');blur=gr.Slider(0,3,0,label='Desenfoque simulado');illum=gr.Slider(.3,1.5,1,label='Iluminación');noise=gr.Slider(0,.15,0,label='Ruido simulado');go=gr.Button('Ejecutar análisis',elem_id='run')
    with gr.Column(scale=3,min_width=400,elem_classes='panel'):
     gr.Markdown('### Visor microscópico')
     with gr.Tabs():
      with gr.Tab('Micrografía'):
       image=gr.Image(value=sample(NAMES[4],41000),type='numpy',height=440,label='Importar imagen o analizar muestra',sources=['upload','clipboard'])
      with gr.Tab('Detección'):
       overlay=gr.Image(height=440,label='Contornos y núcleos · selecciona una célula',interactive=False)
      with gr.Tab('Mapa neuronal'):
       heat=gr.Image(height=440,label='Puntuación nuclear',interactive=False)
      with gr.Tab('Modelo 2D'):
       model2d=gr.Image(height=440,label='Mapa de instancias · selecciona una célula',interactive=False)
     table=gr.Dataframe(headers=HEADERS,interactive=False,label='Resultados celulares')
    with gr.Column(scale=1,min_width=230,elem_classes='panel'):
     summary=gr.Markdown('### Resumen del análisis');crop=gr.Image(height=135,label='Inspector celular',interactive=False);detail=gr.Markdown('Selecciona una célula después del análisis.');plot=gr.Plot(label='Distribución de áreas');csvfile=gr.File(label='Exportar CSV');jsonfile=gr.File(label='Exportar JSON')
   gen.click(lambda k,s:(sample(k,s),'Simulación'),[kind,seed],[image,source]);image.upload(lambda:'Imagen externa (sin validar)',None,source);go.click(run,[image,th,op,scale,source,blur,illum,noise],[overlay,heat,model2d,summary,table,plot,state,csvfile,jsonfile,crop,detail],api_name='detect');overlay.select(pick,state,[crop,detail]);model2d.select(pick,state,[crop,detail])
  with gr.Tab('YOLO · Cámara en vivo'):
   gr.Markdown('### Detección YOLO especializada\nRequiere weights/cells.pt entrenado específicamente. No disponible sin pesos. La cámara común solo permite capturar fotografías de micrografías.')
   with gr.Row():
    cam=gr.Image(sources=['webcam'],streaming=True,type='numpy',height=430,label='Cámara');out=gr.Image(height=430,label='Detección YOLO',interactive=False)
   with gr.Row():
    conf=gr.Slider(.1,.95,.35,label='Confianza');iou=gr.Slider(.1,.9,.5,label='IoU');enabled=gr.Checkbox(False,label='Inferencia continua')
   info=gr.Markdown('Activa la cámara cuando el modelo esté disponible.');boxes=gr.Dataframe(headers=['ID cuadro','Clase','Puntuación','X1','Y1','X2','Y2'],interactive=False)
   def stream(im,c,i,on):
    if not on:return gr.skip(),gr.skip(),gr.skip()
    return live(im,c,i)
   cam.stream(stream,[cam,conf,iou,enabled],[out,boxes,info],stream_every=.35,time_limit=60,concurrency_limit=1)
   file=gr.Image(sources=['upload'],type='numpy',label='Imagen microscópica para YOLO');detect=gr.Button('Detectar imagen YOLO');detect.click(live,[file,conf,iou],[out,boxes,info],api_name='yolo')
  with gr.Tab('Volume Studio · 3D'):
   gr.Markdown('## Reconstrucción y exploración tridimensional\nGenera geometría a partir de la última detección 2D o importa un volumen TIFF. El relieve 2D es una aproximación, no profundidad observada.')
   with gr.Row():
    with gr.Column(scale=1,min_width=220,elem_classes='panel'):
     gr.Markdown('### Relieve de detección')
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
     status3=gr.Markdown('Ejecuta primero el análisis 2D o importa un volumen.')
     with gr.Row():
      obj3=gr.File(label='Exportar OBJ')
      ply3=gr.File(label='Exportar PLY')
   make3.click(lambda r,i,h,o:volume_call(relief,r,i,h,o),[state,cell3,depth3,alpha3],[view3,status3,obj3,ply3],api_name='volume3d')
   makez.click(lambda p,x,z,o:volume_call(stack,p,x,z,o),[zfile,xy3,z3,alpha3],[view3,status3,obj3,ply3],api_name='stack3d')
  with gr.Tab('Información'):
   gr.Markdown('## Trazabilidad\nModelos regenerados durante compilación con datos sintéticos. No hay validación experimental. YOLO requiere pesos especializados. Utiliza únicamente imágenes de investigación no sensibles.')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=int(os.getenv('PORT','7860')));p.add_argument('--host',default='127.0.0.1');args=p.parse_args()
 app.queue(default_concurrency_limit=1,max_size=8).launch(server_name=args.host,server_port=args.port,share=False,theme=THEME,css=CSS,max_file_size='12mb')
