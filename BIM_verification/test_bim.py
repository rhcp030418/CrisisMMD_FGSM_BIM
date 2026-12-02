import sys, copy
sys.path.insert(0, sys.argv[1])
import torch, torchattacks
import experiment as ex
torch.manual_seed(0)
torch.use_deterministic_algorithms(True)
model = ex.DamageNet(pretrained=False)
# 실제 실험처럼 BN 통계가 있는 상태로 만들기 위해 잠깐 train 모드로 몇 배치 통과
model.train()
with torch.no_grad():
    for _ in range(3): model(torch.rand(16,3,64,64))
model.eval().requires_grad_(False)
x = torch.rand(8,3,64,64); x[:, :, :4, :] = 0.0; x[:, :, -4:, :] = 1.0  # 경계 픽셀 포함
y = torch.randint(0,3,(8,))
R = {}
for k in (1,2,4,8):
    eps = k/255
    adv = ex.bim(model, x, y, eps)
    d = (adv-x).abs().max().item()
    R[f"T1 eps={k}/255 Linf<=eps, [0,1]"] = (d <= eps+2e-6) and adv.min()>=0 and adv.max()<=1
# T2: gradient_sign 호출 횟수와 호출 위치
calls=[]; orig=ex.gradient_sign
def spy(m, rgb, labels):
    calls.append(rgb.clone()); return orig(m, rgb, labels)
ex.gradient_sign = spy
ex.bim(model, x, y, 4/255)
ex.gradient_sign = orig
R["T2 gradient computed 5 times"] = len(calls)==5
R["T2 each step uses the updated image"] = all(not torch.equal(calls[i],calls[i+1]) for i in range(4)) and torch.equal(calls[0], x)
# T3: 1-step BIM == FGSM
ex.BIM_STEPS=1
R["T3 BIM(steps=1) == FGSM"] = torch.equal(ex.bim(model,x,y,4/255), ex.fgsm(model,x,y,4/255))
ex.BIM_STEPS=5
# T4: torchattacks BIM 교차검증
eps=4/255; ours=ex.bim(model,x,y,eps)
ta=torchattacks.BIM(model, eps=eps, alpha=eps/5, steps=5)
theirs=ta(x,y)
R["T4 max |ours - torchattacks|"] = (ours-theirs).abs().max().item()
# T5: 모델 고정
before = copy.deepcopy(model.state_dict())
ex.bim(model,x,y,eps)
R["T5 weights & BN stats unchanged"] = all(torch.equal(before[k], v) for k,v in model.state_dict().items())
R["T5 model stays in eval mode"] = not model.training
# T6: 반복할수록 손실 증가
F=torch.nn.functional
cur=x; lo,hi=(x-eps).clamp(0,1),(x+eps).clamp(0,1); losses=[F.cross_entropy(model(x),y).item()]
for _ in range(5):
    cur=torch.maximum(lo,torch.minimum(hi,cur+(eps/5)*ex.gradient_sign(model,cur,y))).detach()
    losses.append(F.cross_entropy(model(cur),y).item())
R["T6 loss per step"] = [round(l,4) for l in losses]
R["T6 BIM final loss >= FGSM loss"] = losses[-1] >= F.cross_entropy(model(ex.fgsm(model,x,y,eps)),y).item()
# T7: eps=0 이면 변화 없음
R["T7 eps=0 -> unchanged"] = torch.equal(ex.bim(model,x,y,0.0), x)
# T8: 재현성
R["T8 deterministic"] = torch.equal(ex.bim(model,x,y,eps), ex.bim(model,x,y,eps))
# T9: eps 투영이 실제로 작동하는지 (보폭*횟수 = eps 이므로 이론상 작동 안 함)
cur=x; active=0
for _ in range(5):
    step=cur+(eps/5)*ex.gradient_sign(model,cur,y)
    eps_only=torch.maximum(x-eps,torch.minimum(x+eps,step))
    active+=(eps_only!=step).sum().item()
    cur=torch.maximum(lo,torch.minimum(hi,step)).detach()
R["T9 pixels cut by the eps bound (not 0/1)"] = active
R["T9 share of pixels at full +-eps"] = round(((adv:=ex.bim(model,x,y,eps))-x).abs().ge(eps-1e-6).float().mean().item(),3)
for k,v in R.items(): print(f"{k}: {v}")
