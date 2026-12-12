"""Render fixed RGB viewpoints from the simulator's current USD mesh and link poses."""
import numpy as np
import torch
import warp as wp

from scripts.active_tactile_stage1.model import rotation


@wp.kernel
def raster(vertices:wp.array3d(dtype=wp.vec3), colors:wp.array2d(dtype=wp.int32),
           uv:wp.array2d(dtype=wp.vec2), textured:wp.array(dtype=wp.int32),
           texture:wp.array2d(dtype=wp.int32), height:int,width:int,
           pixels:wp.array3d(dtype=wp.int64)):
    view,face=wp.tid()
    a=vertices[view,face,0]; b=vertices[view,face,1]; c=vertices[view,face,2]
    if wp.min(a[2],wp.min(b[2],c[2]))<=0.04:
        return
    area=(b[0]-a[0])*(c[1]-a[1])-(c[0]-a[0])*(b[1]-a[1])
    if wp.abs(area)<0.00001:
        return
    x0=wp.max(0,int(wp.floor(wp.min(a[0],wp.min(b[0],c[0])))))
    x1=wp.min(127,int(wp.ceil(wp.max(a[0],wp.max(b[0],c[0])))))
    y0=wp.max(0,int(wp.floor(wp.min(a[1],wp.min(b[1],c[1])))))
    y1=wp.min(127,int(wp.ceil(wp.max(a[1],wp.max(b[1],c[1])))))
    for y in range(y0,y1+1):
        for x in range(x0,x1+1):
            dx=float(x)+0.5-a[0]; dy=float(y)+0.5-a[1]
            u=(dx*(c[1]-a[1])-dy*(c[0]-a[0]))/area
            v=((b[0]-a[0])*dy-(b[1]-a[1])*dx)/area
            w=1.0-u-v
            if u>=0.0 and v>=0.0 and w>=0.0:
                z=1.0/(w/a[2]+u/b[2]+v/c[2])
                color=colors[view,face]
                if textured[face]!=0:
                    st=(uv[face,0]*(w/a[2])+uv[face,1]*(u/b[2])+uv[face,2]*(v/c[2]))*z
                    ix=wp.clamp(int((st[0]-wp.floor(st[0]))*float(width)),0,width-1)
                    iy=wp.clamp(int((1.0-st[1]+wp.floor(st[1]))*float(height)),0,height-1)
                    color=texture[iy,ix]
                key=(wp.int64(z*1000000.0)<<wp.int64(24))|wp.int64(color)
                wp.atomic_min(pixels,view,y,x,key)


class Render:
    def __init__(self,env,eyes,focus):
        from pxr import Sdf,Usd,UsdGeom,UsdShade
        stage=env.sim.stage
        cache=UsdGeom.XformCache()
        arm="/World/envs/env_0/Robot"
        object_path="/World/envs/env_0/object"
        obj=stage.GetPrimAtPath(object_path)
        if not obj:
            obj=stage.GetPrimAtPath("/World/envs/env_0/Object")
        robot=stage.GetPrimAtPath(arm)
        ids={n:i for i,n in enumerate(env.hand.body_names)}
        triangles=[]; colors=[]; links=[]; uvs=[]; textured=[]; texture=None; texture_name=None
        for root in (robot,obj):
            for prim in Usd.PrimRange(root,Usd.TraverseInstanceProxies()):
                if not (prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.Cube)):
                    continue
                image=UsdGeom.Imageable(prim)
                if image.ComputeVisibility()=="invisible" or image.ComputePurpose() in ("guide","proxy"):
                    continue
                body=prim
                while body and body.GetName() not in ids and body!=root:
                    body=body.GetParent()
                if body==root and root==robot:
                    continue
                i=ids[body.GetName()] if root==robot else len(ids)
                transform=cache.ComputeRelativeTransform(prim,body)[0]
                attrs=UsdGeom.Gprim(prim).GetDisplayColorAttr().Get()
                color=np.asarray(attrs[0]) if attrs and len(attrs) else np.array([.55,.57,.60])
                texture_asset=None
                material,_=UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
                if material:
                    for q in Usd.PrimRange(material.GetPrim()):
                        if q.IsA(UsdShade.Shader):
                            for inp in UsdShade.Shader(q).GetInputs():
                                value=inp.Get()
                                if hasattr(value,"path") and value.path and value.path.lower().endswith((".png",".jpg",".jpeg")):
                                    layers=inp.GetAttr().GetPropertyStack()
                                    resolved=value.resolvedPath or (Sdf.ComputeAssetPathRelativeToLayer(layers[0].layer,value.path)
                                                                  if layers else value.path)
                                    texture_asset=(value.path,resolved)
                                if inp.GetBaseName() in ("diffuseColor","diffuse_color_constant") and value is not None:
                                    color=np.asarray(value)
                if prim.IsA(UsdGeom.Mesh):
                    mesh=UsdGeom.Mesh(prim)
                    points=np.array([transform.Transform(x) for x in mesh.GetPointsAttr().Get()])
                    elements=np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
                    face_ids=[]; corners=[]; start=0
                    for n in mesh.GetFaceVertexCountsAttr().Get():
                        corners.extend((start,start+j,start+j+1) for j in range(1,n-1))
                        face_ids.extend((elements[start],elements[start+j],elements[start+j+1]) for j in range(1,n-1))
                        start+=n
                else:
                    from pxr import Gf
                    extent=UsdGeom.Cube(prim).GetSizeAttr().Get()/2
                    points=np.array([transform.Transform(Gf.Vec3d(*x)) for x in extent*np.array(
                        [[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])])
                    face_ids=[[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
                              [1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]]
                # The stock object actor's scale is authored on its root transform.
                if root==obj:
                    scales=np.linalg.norm(np.array(cache.GetLocalToWorldTransform(root))[:3,:3],axis=1)
                    points=points*scales
                if not face_ids:continue
                tri=points[np.asarray(face_ids)]
                coord=np.zeros((len(tri),3,2),dtype=np.float32)
                if texture_asset:
                    import io
                    from PIL import Image
                    import omni.client
                    name,resolved=texture_asset
                    if texture_name is not None and name!=texture_name:
                        raise RuntimeError("Found more than one bound RGB texture in the stock scene")
                    if texture is None:
                        try:
                            image=Image.open(resolved)
                        except (OSError,ValueError):
                            code,_,payload=omni.client.read_file(resolved)
                            if code!=omni.client.Result.OK:
                                raise RuntimeError(f"Cannot load the stock RGB texture {resolved}: {code}")
                            image=Image.open(io.BytesIO(memoryview(payload).tobytes()))
                        texture=np.asarray(image.convert("RGB")).astype(np.int32)
                        texture_name=name
                    var=UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
                    if var and var.ComputeFlattened():
                        uv_data=np.asarray(var.ComputeFlattened())
                        index=np.asarray(corners if var.GetInterpolation()=="faceVarying" else face_ids)
                        coord=uv_data[index]
                    else:
                        raise RuntimeError(f"Missing authored texture coordinates for {prim.GetPath()}")
                uvs.extend(coord)
                textured.extend([int(texture_asset is not None)]*len(tri))
                triangles.extend(tri)
                colors.extend([color]*len(tri))
                links.extend([i]*len(tri))
        if not len(triangles) or len(ids) not in links:
            raise RuntimeError("Unable to extract both stock hand and object visual geometry")
        self.texture_name=texture_name
        texture=np.zeros((1,1,3),dtype=np.int32) if texture is None else texture
        self.height,self.width=texture.shape[:2]
        dev=env.device
        self.env=env
        self.mesh=torch.tensor(np.array(triangles),dtype=torch.float32,device=dev)
        self.ids=torch.tensor(links,device=dev)
        self.uv=torch.as_tensor(np.asarray(uvs),device=dev,dtype=torch.float32).contiguous()
        self.textured=torch.as_tensor(textured,device=dev,dtype=torch.int32)
        self.texture=torch.as_tensor((texture[...,0]<<16)|(texture[...,1]<<8)|texture[...,2],device=dev)
        self.colors=torch.tensor(np.asarray(colors),dtype=torch.float32,device=dev)
        self.eyes=torch.tensor(eyes,device=dev,dtype=torch.float32)
        back=self.eyes-torch.tensor(focus,device=dev)
        back=torch.nn.functional.normalize(back,dim=-1)
        up=torch.tensor([0.,0.,1.],device=dev).expand_as(back)
        right=torch.nn.functional.normalize(torch.cross(up,back,dim=-1),dim=-1)
        vertical=torch.cross(back,right,dim=-1)
        self.camera=torch.stack((right,-vertical,-back),-1)
        self.pixels=torch.empty((2*env.num_envs,128,128),dtype=torch.int64,device=dev)
        self.meshes=len(links)
        wp.init()

    def sample(self, lanes=None):
        env=self.env
        pose=torch.cat((env.hand.data.body_link_state_w[...,:7],
                        env.object.data.root_link_state_w[:,None,:7]),1)
        origins = env.scene.env_origins
        if lanes is not None:
            pose = pose.index_select(0, lanes)
            origins = origins.index_select(0, lanes)
        r=rotation(pose[...,3:])[...,self.ids,:,:]
        p=pose[...,self.ids,:3]-origins[:,None]
        w=self.mesh[None]@r.transpose(-1,-2)+p[:,:,None]
        normal=torch.cross(w[:,:,1]-w[:,:,0],w[:,:,2]-w[:,:,0],dim=-1)
        normal=torch.nn.functional.normalize(normal,dim=-1)
        light=.46+.54*(normal*normal.new_tensor([-.28,-.49,.82])).sum(-1).abs()
        colors=(self.colors[None]*light[...,None]*255).clamp(0,255).int()
        packed=((colors[...,0]<<16)|(colors[...,1]<<8)|colors[...,2])[:,None,:].expand(-1,2,-1)
        x=torch.einsum("nvfki,vij->nvfkj",w[:,None]-self.eyes[None,:,None,None],self.camera)
        xy=x[...,:2]/x[...,2:].clamp_min(.001)*(128*28/21)+64
        vertices=torch.cat((xy,x[...,2:]),-1).reshape(-1,self.meshes,3,3).contiguous()
        p = self.pixels[:2*len(pose)]
        p.fill_((10_000_000<<24)|(22<<16)|(24<<8)|29)
        wp.launch(raster,dim=(vertices.shape[0],self.meshes),inputs=[
            wp.from_torch(vertices,dtype=wp.vec3),wp.from_torch(packed.reshape(-1,self.meshes).contiguous()),
            wp.from_torch(self.uv,dtype=wp.vec2),wp.from_torch(self.textured),wp.from_torch(self.texture),
            self.height,self.width,wp.from_torch(p)],device=str(env.device),stream=wp.stream_from_torch(torch.cuda.current_stream()))
        return torch.stack(((p>>16)&255,(p>>8)&255,p&255),-1).reshape(-1,2,128,128,3).to(torch.uint8)
