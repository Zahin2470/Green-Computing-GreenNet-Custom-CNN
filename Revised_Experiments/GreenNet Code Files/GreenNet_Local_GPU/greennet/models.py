"""Architecture definitions transcribed from Update_greennet-all-datasets-train-validation-test.ipynb cells 8 and 10. No historical weights/results are included."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import (mobilenet_v2, mobilenet_v3_small, efficientnet_b0, shufflenet_v2_x1_0, MobileNet_V2_Weights, MobileNet_V3_Small_Weights, EfficientNet_B0_Weights, ShuffleNet_V2_X1_0_Weights)
class DepthwiseSeparableBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.dw    = nn.Conv2d(in_ch, in_ch,  kernel_size=3, padding=1, groups=in_ch, bias=False)
        self.pw    = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn_dw = nn.BatchNorm2d(in_ch)
        self.bn_pw = nn.BatchNorm2d(out_ch)
        self.act   = nn.ReLU6(inplace=True)

    def forward(self, x):
        x = self.act(self.bn_dw(self.dw(x)))
        x = self.act(self.bn_pw(self.pw(x)))
        return x


class ResidualDSBlock(nn.Module):
    """
    DSC block with residual skip connection.
    Skip uses 1×1 conv to match channels when in_ch != out_ch.
    Residuals dramatically improve gradient flow — critical for 85%+ CIFAR.
    """
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.dsblock = DepthwiseSeparableBlock(in_ch, out_ch)
        # 1×1 projection for skip when channel dims differ
        self.skip = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch)
        ) if in_ch != out_ch else nn.Identity()
        self.act = nn.ReLU6(inplace=True)

    def forward(self, x):
        return self.act(self.dsblock(x) + self.skip(x))


class GreenNet(nn.Module):
    """
    Redesigned for CIFAR-10 85%+ target.

    MNIST  (base_channels=16): 16→32→48          ~12K params  <0.1MB
    CIFAR  (base_channels=64): 64→128→192→256    ~174K params ~1.0MB

    Key changes:
      • ResidualDSBlock — skip connections fix vanishing gradients in 4-stage net
      • 4th stage added — deeper feature hierarchy needed for natural images
      • base_channels=64 for CIFAR — 4× wider than before (was 32→64→96)
      • Dropout reduced 0.2 — wider model less prone to overfitting
    """
    def __init__(self, num_classes=10, in_channels=1, base_channels=16):
        super().__init__()
        c1 = base_channels          # 16  / 64
        c2 = base_channels * 2      # 32  / 128
        c3 = base_channels * 3      # 48  / 192
        c4 = base_channels * 4      # 64  / 256

        # Stage 1 — standard entry conv
        self.stage1 = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(2, 2)
        )
        # Stage 2 — residual DSC
        self.stage2 = nn.Sequential(
            ResidualDSBlock(c1, c2),
            nn.MaxPool2d(2, 2)
        )
        # Stage 3 — residual DSC
        self.stage3 = ResidualDSBlock(c2, c3)

        # Stage 4 — residual DSC (deeper hierarchy)
        self.stage4 = ResidualDSBlock(c3, c4)

        self.gap  = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(0.2)
        self.fc   = nn.Linear(c4, num_classes)

    def forward(self, x):
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        x = self.drop(x)
        return self.fc(x)


class TinyMLResNetBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.c1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=True)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.c2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=True)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.shortcut = (nn.Identity() if in_ch == out_ch and stride == 1
                         else nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=True))
    def forward(self, x):
        z = F.relu(self.bn1(self.c1(x)), inplace=False)
        z = self.bn2(self.c2(z))
        return F.relu(z + self.shortcut(x), inplace=False)

class MLPerfTinyResNet8Adapted(nn.Module):
    """Task-adapted PyTorch reimplementation of MLCommons Tiny ResNet v1.

    Reference architecture: stem(26); ResBlock(26,stride1);
    ResBlock(52,stride2); ResBlock(104,stride2); GAP; Dense(10).
    Changes vs reference: grayscale input option, PyTorch batchnorm defaults,
    logits rather than softmax (required by CrossEntropyLoss); no pretraining.
    """
    def __init__(self, in_channels=3, num_classes=10, base_filters=26):
        super().__init__()
        c = base_filters
        self.stem = nn.Sequential(nn.Conv2d(in_channels,c,3,padding=1,bias=True),
                                  nn.BatchNorm2d(c),nn.ReLU(inplace=False))
        self.block1 = TinyMLResNetBlock(c,c,1)
        self.block2 = TinyMLResNetBlock(c,2*c,2)
        self.block3 = TinyMLResNetBlock(2*c,4*c,2)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(4*c,num_classes)
    def forward(self,x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        return self.fc(torch.flatten(self.avg_pool(x),1))


def adapt_mobilenetv2(in_channels=3, num_classes=10, pretrained=True):
    weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
    m = mobilenet_v2(weights=weights)
    
    # Surgical replacement of the first layer
    old = m.features[0][0]
    m.features[0][0] = nn.Conv2d(
        in_channels, old.out_channels, 
        kernel_size=3, stride=1, # Stride 1 preserves resolution for 32x32 images
        padding=1, bias=False
    )
    
    # Update Classifier
    m.classifier[1] = nn.Linear(m.last_channel, num_classes)
    return m

# ── EfficientNet-B0 ───────────────────────────────────────────────────────────
def adapt_efficientnet_b0(in_channels=3, num_classes=10, pretrained=True):
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    m = efficientnet_b0(weights=weights)
    
    old = m.features[0][0]
    m.features[0][0] = nn.Conv2d(
        in_channels, old.out_channels, 
        kernel_size=3, stride=1, # Optimized for CIFAR/MNIST
        padding=1, bias=False
    )
    
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    return m

# ── MobileNetV3-Small ─────────────────────────────────────────────────────────
def adapt_mobilenetv3_small(in_channels=3, num_classes=10, pretrained=True):
    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    m = mobilenet_v3_small(weights=weights)
    
    old = m.features[0][0]
    m.features[0][0] = nn.Conv2d(
        in_channels, old.out_channels, 
        kernel_size=3, stride=1, 
        padding=1, bias=False
    )
    
    # MV3 classifier is at index 3
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, num_classes)
    return m

# ── ShuffleNetV2 ──────────────────────────────────────────────────────────────
def adapt_shufflenetv2(in_channels=3, num_classes=10, pretrained=True):
    weights = ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1 if pretrained else None
    m = shufflenet_v2_x1_0(weights=weights)
    
    old = m.conv1[0]
    m.conv1[0] = nn.Conv2d(
        in_channels, old.out_channels, 
        kernel_size=3, stride=1, 
        padding=1, bias=False
    )
    
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


MODELS = ['GreenNet','TinyML-ResNet8','MobileNetV2','MobileNetV3-Small','EfficientNet-B0','ShuffleNetV2']
CORE = MODELS[:3]
def shape(dataset): return (3,32,32) if dataset=='CIFAR-10' else (1,28,28)
def build(job, download=False):
    c=shape(job['dataset'])[0]; name=job['model']
    if name=='GreenNet': return GreenNet(in_channels=c,base_channels=64 if c==3 else 16)
    if name=='TinyML-ResNet8': return MLPerfTinyResNet8Adapted(in_channels=c,base_filters=job.get('width',26))
    f={'MobileNetV2':adapt_mobilenetv2,'MobileNetV3-Small':adapt_mobilenetv3_small,'EfficientNet-B0':adapt_efficientnet_b0,'ShuffleNetV2':adapt_shufflenetv2}[name]
    return f(in_channels=c,pretrained=download and job['init']=='imagenet_v1')
def parameter_count(model): return sum(p.numel() for p in model.parameters())
