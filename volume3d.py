"""Bounded 3D geometry from detected instances or grayscale ZYX stacks."""
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import marching_cubes
import tempfile
from pathlib import Path
import tifffile

def surface(mask, spacing=(1,1,1), step=1):
    if not np.any(mask): raise ValueError("No se detectaron estructuras.")
    v,f,_,_=marching_cubes(np.pad(mask.astype(np.uint8),1),level=.5,spacing=spacing,step_size=step)
    v-=np.asarray(spacing)
    return v[:,::-1], f[:,::-1]

def from_detection(result, cell_id=0, height=12):
    if result is None: raise ValueError("Ejecuta primero el análisis 2D.")
    labels=result["labels"]; height=int(height); cell_id=int(cell_id)
    if not 3<=height<=40: raise ValueError("Altura fuera de rango.")
    if labels.size>262144: raise ValueError("Para 3D utiliza imágenes de hasta 512 × 512.")
    ids=[r["id"] for r in result["report"]["cells"] if not cell_id or r["id"]==cell_id]
    if not ids: raise ValueError("No hay instancias para el ID solicitado.")
    if len(ids)>150: raise ValueError("Selecciona una instancia: máximo 150 por escena.")
    meshes=[]
    for i in ids:
        yy,xx=np.where(labels==i); y0,x0=int(yy.min()),int(xx.min())
        m=labels[y0:yy.max()+1,x0:xx.max()+1]==i
        d=ndi.distance_transform_edt(np.pad(m,1))[1:-1,1:-1]
        # Rounded relief: height is chosen by the user, not measured.
        h=np.sqrt(d/max(float(d.max()),1))*height/2
        z=np.arange(height+1)-height/2
        solid=(abs(z[:,None,None])<=h[None,:,:])&m[None,:,:]
        # Resample oversized instances before meshing; retain original coordinate scale.
        stride=max(1,int(np.ceil(np.sqrt(m.sum()/1500))))
        if stride>1:
            reduced=ndi.maximum_filter(solid,size=(1,stride,stride))[:,::stride,::stride]
            v,f=surface(reduced,(1,stride,stride))
        else:
            v,f=surface(solid)
        v+=np.array([x0,y0,-height/2]);meshes.append((i,v,f))
    return meshes,"Relieve conceptual derivado de máscaras 2D; resolución adaptativa en instancias grandes; altura artificial; unidades de píxel."

def from_stack(path,xy,z):
    if not path: raise ValueError("Importa un TIFF ZYX.")
    if not np.isfinite([xy,z]).all() or min(xy,z)<=0: raise ValueError("Calibración positiva requerida.")
    with tifffile.TiffFile(path) as tf:
        s=tf.series[0]
        if len(s.shape)!=3 or s.axes not in ("ZYX","QYX","IYX") or max(s.shape[1:])>256 or not 2<=s.shape[0]<=32:
            raise ValueError("TIFF monocanal ZYX, 2–32 cortes, máximo 256 × 256.")
        a=s.asarray().astype(np.float32)
    if not np.isfinite(a).all(): raise ValueError("Volumen con valores no finitos.")
    from eyescope_engine import MODEL, LOCK
    from lab import analyze
    lo,hi=np.percentile(a,[1,99]); a=np.clip((a-lo)/max(hi-lo,1e-6),0,1)
    with LOCK: mask=np.stack([analyze(MODEL,p).argmax(0)>0 for p in a])
    v,f=surface(mask,(float(z),float(xy),float(xy)))
    return [(1,v,f)],f"Volumen TIFF segmentado por cortes 2D; calibración proporcionada por el usuario; {int(mask.sum())*xy*xy*z:.2f} µm³ candidatos, sin validación experimental."

def output(meshes,description,opacity=.85):
    import plotly.graph_objects as go
    from matplotlib.colors import to_hex
    colors=["#48e8ba","#649cff","#b59ae8","#f5cb72","#45c7e8"]
    fig=go.Figure(); folder=Path(tempfile.mkdtemp(prefix="eyescope3d_"));obj=folder/"eyescope.obj"; ply=folder/"eyescope.ply"; offset=0
    total_v=sum(len(v) for _,v,f in meshes);total_f=sum(len(f) for _,v,f in meshes)
    if total_v>180000 or total_f>360000:
        kept=[];nv=nf=0
        for mesh in sorted(meshes,key=lambda m:len(m[1]),reverse=True):
            _,v,f=mesh
            if nv+len(v)<=180000 and nf+len(f)<=360000:
                kept.append(mesh);nv+=len(v);nf+=len(f)
        if not kept:raise ValueError("La instancia supera el presupuesto de geometría; reduce la altura o selecciona otra región.")
        description+=f" Se muestran {len(kept)} de {len(meshes)} instancias por límite de memoria."
        meshes=kept;total_v=nv;total_f=nf
    with obj.open("w") as fo,ply.open("w") as fp:
        fo.write("# "+description+"\n")
        fp.write(f"ply\nformat ascii 1.0\nelement vertex {total_v}\nproperty float x\nproperty float y\nproperty float z\nelement face {total_f}\nproperty list uchar int vertex_indices\nend_header\n")
        for i,v,f in meshes:
            fig.add_trace(go.Mesh3d(x=v[:,0],y=v[:,1],z=v[:,2],i=f[:,0],j=f[:,1],k=f[:,2],name=f"Instancia {i}",color=colors[i%len(colors)],opacity=float(opacity),flatshading=False,lighting=dict(ambient=.45,diffuse=.8,specular=.35),hovertemplate="Instancia "+str(i)+"<extra></extra>",showlegend=len(meshes)<=15))
            fo.write(f"o cell_{i}\n")
            for x,y,z in v: fo.write(f"v {x:.5f} {y:.5f} {z:.5f}\n");fp.write(f"{x:.5f} {y:.5f} {z:.5f}\n")
            for a,b,c in f:fo.write(f"f {a+offset+1} {b+offset+1} {c+offset+1}\n")
            offset+=len(v)
        offset=0
        for _,v,f in meshes:
            for a,b,c in f:fp.write(f"3 {a+offset} {b+offset} {c+offset}\n")
            offset+=len(v)
    units="µm" if description.startswith("Volumen") else "px"
    fig.update_layout(template="plotly_dark",paper_bgcolor="#08121e",height=620,margin=dict(l=0,r=0,t=20,b=0),scene=dict(aspectmode="data",xaxis_title=f"X ({units})",yaxis_title=f"Y ({units})",zaxis_title=f"Z ({units})",camera=dict(eye=dict(x=1.5,y=1.5,z=1.2))))
    return fig,description+f" | {total_v:,} vértices · {total_f:,} caras",str(obj),str(ply)

def relief(result,cell_id,height,opacity):
    return output(*from_detection(result,cell_id,height),opacity)

def stack(path,xy,z,opacity):
    return output(*from_stack(path,xy,z),opacity)
