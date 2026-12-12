"""Controlled original-versus-mmap checks before optimizing the live path."""
from copy import deepcopy
import time
import numpy as np
import torch
from benchmarks.tactile_pusht.source import save_json


def benchmark(model,data,optimizer,store,out,step,n):
    if (out/"rgb-profile.json").exists():
        return
    stochastic=torch.random.get_rng_state()
    cuda_rng=torch.cuda.get_rng_state()
    params=[p for p in model.parameters() if p.requires_grad]
    saved=[p.detach().clone() for p in params]
    state=deepcopy(optimizer.state_dict())
    results={}
    comparisons={}
    for spatial,drop in ((.25,.10),(.50,.25)):
        checks=[]
        for enabled in (False,True):
            if enabled:
                data.enable_rgb_store(store)
            elif hasattr(data,"rgb_store"):
                del data.rgb_store
                data.prefetcher.shutdown()
                del data.prefetcher
            times=[]
            for trial in range(3):
                for p,value in zip(params,saved):
                    p.data.copy_(value)
                optimizer.load_state_dict(deepcopy(state))
                torch.manual_seed(716+trial)
                if enabled:
                    data.prefetch(n,811+trial,spatial,drop)
                torch.cuda.synchronize()
                start=time.perf_counter()
                batch=data.batch(n,811+trial,spatial,drop,teacher=True)
                torch.cuda.synchronize()
                loading=time.perf_counter()-start
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda",dtype=torch.bfloat16,enabled=torch.cuda.is_bf16_supported()):
                    loss,*_=model.losses(batch,batch["visual"],batch["teacher"],batch["visible"],"student","curriculum")
                loss.backward()
                grads=[None if p.grad is None else p.grad.detach().clone() for p in params]
                torch.nn.utils.clip_grad_norm_(params,1.)
                optimizer.step()
                torch.cuda.synchronize()
                times.append([time.perf_counter()-start,loading])
                snap=(batch["visual"].clone(),batch["teacher"],loss.detach(),grads,[p.detach().clone() for p in params])
                if not enabled:
                    checks.append(snap)
                else:
                    for expected,actual in zip(checks[trial][:3],snap[:3]):
                        torch.testing.assert_close(expected,actual,rtol=0,atol=0)
                    for a,b in zip(checks[trial][3],grads):
                        if a is not None:
                            torch.testing.assert_close(a,b,rtol=0,atol=0)
                    for a,b in zip(checks[trial][4],snap[4]):
                        torch.testing.assert_close(a,b,rtol=0,atol=0)
            t=np.mean(times[1:],axis=0)
            results[f"{spatial}/{enabled}"]={"seconds_per_step":float(t[0]),"load_seconds":float(t[1]),
                                        "samples_per_second":float(n/t[0])}
        comparisons[str(spatial)]="Exact embeddings, teacher targets, loss, gradients and optimizer-updated parameters"
    for p,value in zip(params,saved):
        p.data.copy_(value)
    optimizer.load_state_dict(state)
    optimizer.zero_grad(set_to_none=True)
    torch.random.set_rng_state(stochastic)
    torch.cuda.set_rng_state(cuda_rng)
    blind=data.batch(n,991,1.,1.,teacher=True)
    assert blind["visual"] is None
    save_json(out/"rgb-profile.json",{"resumed_checkpoint_step":step-1,"results":results,"equivalence":comparisons,
              "peak_gpu_bytes":torch.cuda.max_memory_allocated(),"global_batch":n,
              "rgb_store":"shared uint8 mmap, CPU frame gather and pinned asynchronous transfer",
              "ddp":"Single-GPU path retains global SIGReg semantics; DDP throughput remains unverified."})
