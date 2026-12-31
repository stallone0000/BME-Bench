from phantom import profiles

profiles[8] = (*profiles[8][:7], 0.016, *profiles[8][8:])
from phantom import phantom
from predict import *
from losses import field_loss

torch.manual_seed(335)
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
net = FieldNet(5, 1, 8)
net.out.bias.data.fill_(0.35)
train = []
for i in range(96):
    args, f, _ = phantom(33867 + i, i % 12)
    train.append(
        (channels(args[6], args[5]), torch.tensor(f[:, None], dtype=torch.float32))
    )
xx, yy = map(torch.cat, zip(*train))
opt = torch.optim.AdamW(net.parameters(), lr=0.003)
for it in range(1200):
    if it == 950:
        opt.param_groups[0]["lr"] = 0.0005
    j = torch.randint(len(xx), (24,))
    opt.zero_grad()
    p = F.relu(net(xx[j]))
    loss, _ = field_loss(p, yy[j], 1, 0.5, 0.3, 0.2)
    loss.backward()
    opt.step()
    if it % 200 == 0:
        print(it, loss.item(), flush=True)
torch.nn.utils.parameters_to_vector(net.parameters()).detach().numpy().tofile(
    "/workspace/field.f32"
)
