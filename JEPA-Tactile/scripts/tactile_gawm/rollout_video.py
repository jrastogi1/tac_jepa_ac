"""Capture simulator link poses and render a labeled rollout MP4."""
import json

import numpy as np


class PoseCapture:
    def __init__(self,env,lane):
        from pxr import Usd,UsdGeom

        self.env,self.lane=env,lane
        self.poses,self.errors=[],[]
        stage=env.sim.stage
        arm="/World/envs/env_0/Robot"
        bodies={name:i for i,name in enumerate(env.hand.body_names)}
        cache=UsdGeom.XformCache()
        self.triangles,self.body_ids=[],[]
        for prim in Usd.PrimRange(stage.GetPrimAtPath(arm),Usd.TraverseInstanceProxies()):
            if not prim.IsA(UsdGeom.Mesh):
                continue
            image=UsdGeom.Imageable(prim)
            if image.ComputeVisibility()=="invisible" or image.ComputePurpose()=="guide":
                continue
            link=prim
            while link and link.GetName() not in bodies:
                link=link.GetParent()
            if not link:
                continue
            mesh=UsdGeom.Mesh(prim)
            transform=cache.ComputeRelativeTransform(prim,link)[0]
            points=np.array([transform.Transform(p) for p in mesh.GetPointsAttr().Get()])
            ids=np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
            cursor=0
            for n in mesh.GetFaceVertexCountsAttr().Get():
                for j in range(1,n-1):
                    self.triangles.append(points[ids[[cursor,cursor+j,cursor+j+1]]])
                    self.body_ids.append(bodies[link.GetName()])
                cursor+=n


    def frame(self,error,alive):
        if bool(alive[self.lane]):
            env,lane=self.env,self.lane
            hand=env.hand.data.body_link_state_w[lane,:,:7].cpu().numpy()
            obj=env.object.data.root_link_state_w[lane,None,:7].cpu().numpy()
            self.poses.append(np.concatenate((hand,obj)))
            self.errors.append(float(error[lane].rad2deg()))

    def save(self,path,row):
        np.savez_compressed(path,poses=np.asarray(self.poses),errors=self.errors,
                            triangles=np.asarray(self.triangles).reshape(-1,3,3),body_ids=np.asarray(self.body_ids,dtype=int),
                            episode=json.dumps(row))


def render(source,target):
    import subprocess
    import imageio_ffmpeg
    from PIL import Image,ImageDraw,ImageFont
    from scipy.spatial.transform import Rotation

    with np.load(source) as f:
        poses,errors,tri,ids=[f[k] for k in ("poses","errors","triangles","body_ids")]
        row=json.loads(f["episode"].item())
    assert len(poses)==len(errors)>0
    faces=np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
                    [1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]])
    cube=.03*np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])
    color=np.vstack((np.tile([152,169,188],(len(tri),1)),
          np.repeat([[224,119,58],[246,192,78],[93,158,209],[83,177,139],[195,99,130],[164,139,202]],2,axis=0)))
    schematic=not len(tri)
    tri=np.concatenate((tri,cube[faces]))
    ids=np.append(ids,np.full(len(faces),poses.shape[1]-1))
    eye=np.array([.52,-.76,.63]); eye/=np.linalg.norm(eye)
    right=np.cross([0.,0.,1.],eye); right/=np.linalg.norm(right)
    view=np.stack((right,-np.cross(eye,right),eye),axis=1)
    center=.42*poses[0,0,:3]+.58*poses[0,-1,:3]
    title=ImageFont.truetype("DejaVuSans-Bold.ttf",30)
    font=ImageFont.truetype("DejaVuSans.ttf",20)
    cmd=[imageio_ffmpeg.get_ffmpeg_exe(),"-y","-loglevel","error","-f","rawvideo","-pix_fmt","rgb24",
         "-s","960x720","-r","15","-i","-","-c:v","libx264","-pix_fmt","yuv420p","-movflags","+faststart",str(target)]
    ts=sorted(set(range(0,len(poses),2))|{len(poses)-1})
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as encoder:
        for t in ts:
            pose=poses[t]
            rot=Rotation.from_quat(pose[:,[4,5,6,3]]).as_matrix()[ids]
            mesh=np.einsum("fij,fkj->fki",rot,tri)+pose[ids,None,:3]-center
            normal=np.cross(mesh[:,1]-mesh[:,0],mesh[:,2]-mesh[:,0])
            normal/=np.linalg.norm(normal,axis=-1,keepdims=True).clip(1e-10)
            lit=(color*(.48+.52*np.maximum(normal@eye,0))[:,None]).astype(np.uint8)
            projected=mesh@view
            pixels=np.rint(projected[...,:2]*2000+[480,365]).astype(int)
            im=Image.new("RGB",(960,720),"#102033"); draw=ImageDraw.Draw(im)
            if schematic:
                pts=(pose[:-1,:3]-center)@view
                points=pts[:,:2]*2000+[480,365]
                dist=np.linalg.norm(pts[:,None,:]-pts[None,:,:],axis=-1)
                for j,q in enumerate(points):
                    nearest=np.argsort(dist[j])[1:3]
                    for k in nearest:
                        if dist[j,k]<.055:
                            draw.line([tuple(q),tuple(points[k])],fill="#7891aa",width=9)
                    draw.ellipse((q[0]-6,q[1]-6,q[0]+6,q[1]+6),fill="#bdd1e8")
            for i in np.argsort(projected[...,2].mean(1)):
                draw.polygon([tuple(p) for p in pixels[i]],fill=tuple(lit[i]))
            draw.rectangle((0,0,960,114),fill="#102033")
            draw.text((24,17),"GAWM M2 · tactile-only closed-loop rollout",font=title,fill="white")
            draw.text((25,57),f"Goal {row['target_angle_deg']:.1f}°  |  axis "+", ".join(f"{x:+.2f}" for x in row["axis"]),font=font,fill="#c9d9ee")
            draw.text((25,85),f"t = {(t+1)/30:.2f} s   ·   angular error {errors[t]:.1f}°"+("   ·   schematic hand" if schematic else ""),font=font,fill="#f3c978")
            draw.rectangle((0,660,960,720),fill="#102033")
            outcome="Success" if row["terminal"] else "Failure"
            retention="dropped" if row["drop"] else "object retained" if row["retained"] else "ended early"
            draw.text((25,678),f"Trial {row['lane']}  |  {outcome}  |  {retention}  |  final error {row['final_deg']:.1f}°",
                      font=font,fill="white")
            encoder.stdin.write(im.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("Video encoder failed")


if __name__=="__main__":
    import argparse
    from pathlib import Path
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("target",type=Path)
    a=p.parse_args()
    render(a.source,a.target)
