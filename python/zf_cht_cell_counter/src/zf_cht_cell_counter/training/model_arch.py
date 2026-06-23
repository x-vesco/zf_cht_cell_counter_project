import torch
import torch.nn as nn
import torch.nn.functional as F

##  U-Net implementation from https://medium.com/@fernandopalominocobo/mastering-u-net-a-step-by-step-guide-to-segmentation-from-scratch-with-pytorch-6a17c5916114
##------------------------START OF SAID FUNCTIONS-------------------------------
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv_op = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv_op(x)
    

class DownSample(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = DoubleConv(in_channels, out_channels)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        down = self.conv(x)
        p = self.pool(down)

        return down, p
    
class UpSample(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels//2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        if x1.shape[-2:] != x2.shape[-2:]:
            x1 = F.interpolate(x1, size=x2.shape[-2:], mode="bilinear", align_corners=False)        
        x = torch.cat([x1, x2], 1)
        return self.conv(x)
    
class UNet(nn.Module):
    def __init__(self, in_channels, num_classes, rgb_to_grey: str):
        super().__init__()
        
        self.rgb_to_grey = rgb_to_grey
        # Handle the two grayscale modes:
        if self.rgb_to_grey == 'learn_grey':
            self.conv_rgb_fluid = nn.Conv2d(3, 1, kernel_size=1) # learned gsl
            in_channels = 1  # after conversion, the network sees only 1 channel
        elif self.rgb_to_grey in {"none", "rgb"}:
            in_channels = 3
        elif self.rgb_to_grey in {"stdgreyconv", "pick_red", "pick_green", "pick_blue", "auto"}:
            in_channels = 1
            print(f"USING {in_channels} CHANNELS")
        else:
            raise ValueError(f"Unknown rgb_to_grey mode: {self.rgb_to_grey}")
            
        self.down_convolution_1 = DownSample(in_channels, 64)
        self.down_convolution_2 = DownSample(64, 128)
        self.down_convolution_3 = DownSample(128, 256)
        self.down_convolution_4 = DownSample(256, 512)

        self.bottle_neck = DoubleConv(512, 1024)

        self.up_convolution_1 = UpSample(1024, 512)
        self.up_convolution_2 = UpSample(512, 256)
        self.up_convolution_3 = UpSample(256, 128)
        self.up_convolution_4 = UpSample(128, 64)

        self.out = nn.Conv2d(in_channels=64, out_channels=num_classes, kernel_size=1)

    def forward(self, x):
        input_size = x.shape[-2:]
        
        # If we have learned grayscale, pass through the learnable conv
        if self.rgb_to_grey == 'learn_grey':
            if x.size(1) != int(1):
                x = self.conv_rgb_fluid(x)

        down_1, p1 = self.down_convolution_1(x)
        down_2, p2 = self.down_convolution_2(p1)
        down_3, p3 = self.down_convolution_3(p2)
        down_4, p4 = self.down_convolution_4(p3)

        b = self.bottle_neck(p4)

        up_1 = self.up_convolution_1(b, down_4)
        up_2 = self.up_convolution_2(up_1, down_3)
        up_3 = self.up_convolution_3(up_2, down_2)
        up_4 = self.up_convolution_4(up_3, down_1)

        out = self.out(up_4)
        if out.shape[-2:] != input_size:
            out = F.interpolate(out, size=input_size, mode="bilinear", align_corners=False)
        return out
### small Unet -- maybe b/c ROIs are so small ####
class small_UNet(nn.Module):
    def __init__(self, in_channels, num_classes, rgb_to_grey: str):
        super().__init__()
        
        self.rgb_to_grey = rgb_to_grey
        # Handle the two grayscale modes:
        if self.rgb_to_grey == 'learn_grey':
            self.conv_rgb_fluid = nn.Conv2d(3, 1, kernel_size=1) # learned gsl
            in_channels = 1  # after conversion, the network sees only 1 channel
        elif self.rgb_to_grey in {"none", "rgb"}:
            in_channels = 3
        elif self.rgb_to_grey in {
            "stdgreyconv", "pick_red", "pick_green", "pick_blue", "auto"}:
            in_channels = 1
        else:
            raise ValueError(f"Unknown rgb_to_grey mode: {self.rgb_to_grey}")
            
        self.down_convolution_1 = DownSample(in_channels, 64)
        self.down_convolution_2 = DownSample(64, 128)
        self.down_convolution_3 = DownSample(128, 256)

        self.bottle_neck = DoubleConv(256, 512)

        self.up_convolution_1 = UpSample(512, 256)
        self.up_convolution_2 = UpSample(256, 128)
        self.up_convolution_3 = UpSample(128, 64)

        self.out = nn.Conv2d(in_channels=64, out_channels=num_classes, kernel_size=1)

    def forward(self, x):
        input_size = x.shape[-2:]
        
        # If we have learned grayscale, pass through the learnable conv
        if self.rgb_to_grey == 'learn_grey':
            if x.size(1) != int(1):
                x = self.conv_rgb_fluid(x)

        down_1, p1 = self.down_convolution_1(x)
        down_2, p2 = self.down_convolution_2(p1)
        down_3, p3 = self.down_convolution_3(p2)

        b = self.bottle_neck(p3)

        up_1 = self.up_convolution_1(b, down_3)
        up_2 = self.up_convolution_2(up_1, down_2)
        up_3 = self.up_convolution_3(up_2, down_1)
        
        out = self.out(up_3)
        if out.shape[-2:] != input_size:
            out = F.interpolate(out, size=input_size, mode="bilinear", align_corners=False)        
        return out

class VGGBlock(nn.Module):
    ## FROM CODEX ##
    def __init__(self, in_channels, middle_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, middle_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(middle_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(middle_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class unet_plus_plus(nn.Module):
    """
    FROM CODEX 
    UNet++ / Nested U-Net with dense skip pathways.
    This follows the common PyTorch UNet++ layout (x_i_j nodes), where x_i_0
    is the encoder column and x_i_j concatenates all prior nodes at the same
    resolution with the upsampled deeper node.
    """
    def __init__(self, in_channels=3, num_classes=1, rgb_to_grey: str = "rgb"):
        super().__init__()

        self.rgb_to_grey = rgb_to_grey
        if self.rgb_to_grey == "learn_grey":
            self.conv_rgb_fluid = nn.Conv2d(3, 1, kernel_size=1)
            in_channels = 1
        elif self.rgb_to_grey in {"none", "rgb"}:
            in_channels = 3
        elif self.rgb_to_grey in {
            "stdgreyconv", "pick_red", "pick_green", "pick_blue", "auto"}:
            in_channels = 1
        else:
            raise ValueError(f"Unknown rgb_to_grey mode: {self.rgb_to_grey}")

        nb_filter = [32, 64, 128, 256, 512]

        self.pool = nn.MaxPool2d(2, 2)

        self.conv0_0 = VGGBlock(in_channels, nb_filter[0], nb_filter[0])
        self.conv1_0 = VGGBlock(nb_filter[0], nb_filter[1], nb_filter[1])
        self.conv2_0 = VGGBlock(nb_filter[1], nb_filter[2], nb_filter[2])
        self.conv3_0 = VGGBlock(nb_filter[2], nb_filter[3], nb_filter[3])
        self.conv4_0 = VGGBlock(nb_filter[3], nb_filter[4], nb_filter[4])

        self.conv0_1 = VGGBlock(nb_filter[0] + nb_filter[1], nb_filter[0], nb_filter[0])
        self.conv1_1 = VGGBlock(nb_filter[1] + nb_filter[2], nb_filter[1], nb_filter[1])
        self.conv2_1 = VGGBlock(nb_filter[2] + nb_filter[3], nb_filter[2], nb_filter[2])
        self.conv3_1 = VGGBlock(nb_filter[3] + nb_filter[4], nb_filter[3], nb_filter[3])

        self.conv0_2 = VGGBlock(nb_filter[0] * 2 + nb_filter[1], nb_filter[0], nb_filter[0])
        self.conv1_2 = VGGBlock(nb_filter[1] * 2 + nb_filter[2], nb_filter[1], nb_filter[1])
        self.conv2_2 = VGGBlock(nb_filter[2] * 2 + nb_filter[3], nb_filter[2], nb_filter[2])

        self.conv0_3 = VGGBlock(nb_filter[0] * 3 + nb_filter[1], nb_filter[0], nb_filter[0])
        self.conv1_3 = VGGBlock(nb_filter[1] * 3 + nb_filter[2], nb_filter[1], nb_filter[1])

        self.conv0_4 = VGGBlock(nb_filter[0] * 4 + nb_filter[1], nb_filter[0], nb_filter[0])

        self.final = nn.Conv2d(nb_filter[0], num_classes, kernel_size=1)

    @staticmethod
    def _up_to(x, skip):
        return F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=True)

    def forward(self, x):
        input_size = x.shape[-2:]
        if self.rgb_to_grey == "learn_grey" and x.size(1) != 1:
            x = self.conv_rgb_fluid(x)

        x0_0 = self.conv0_0(x)
        x1_0 = self.conv1_0(self.pool(x0_0))
        x0_1 = self.conv0_1(torch.cat([x0_0, self._up_to(x1_0, x0_0)], dim=1))

        x2_0 = self.conv2_0(self.pool(x1_0))
        x1_1 = self.conv1_1(torch.cat([x1_0, self._up_to(x2_0, x1_0)], dim=1))
        x0_2 = self.conv0_2(torch.cat([x0_0, x0_1, self._up_to(x1_1, x0_0)], dim=1))

        x3_0 = self.conv3_0(self.pool(x2_0))
        x2_1 = self.conv2_1(torch.cat([x2_0, self._up_to(x3_0, x2_0)], dim=1))
        x1_2 = self.conv1_2(torch.cat([x1_0, x1_1, self._up_to(x2_1, x1_0)], dim=1))
        x0_3 = self.conv0_3(torch.cat([x0_0, x0_1, x0_2, self._up_to(x1_2, x0_0)], dim=1))

        x4_0 = self.conv4_0(self.pool(x3_0))
        x3_1 = self.conv3_1(torch.cat([x3_0, self._up_to(x4_0, x3_0)], dim=1))
        x2_2 = self.conv2_2(torch.cat([x2_0, x2_1, self._up_to(x3_1, x2_0)], dim=1))
        x1_3 = self.conv1_3(torch.cat([x1_0, x1_1, x1_2, self._up_to(x2_2, x1_0)], dim=1))
        x0_4 = self.conv0_4(torch.cat([x0_0, x0_1, x0_2, x0_3, self._up_to(x1_3, x0_0)], dim=1))

        out = self.final(x0_4)
        if out.shape[-2:] != input_size:
            out = F.interpolate(out, size=input_size, mode="bilinear", align_corners=False)
        return out

UNetPlusPlus = unet_plus_plus

#### ----------------------------------------------------------------------#####
#### creating attention-U-Net based on this github directory linked below
#### https://github.com/LeeJunHyun/Image_Segmentation/blob/master/network.py
class Attention_block(nn.Module):
    def __init__(self,F_g,F_l,F_int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1,stride=1,padding=0,bias=True),
            nn.BatchNorm2d(F_int)
            )
        
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1,stride=1,padding=0,bias=True),
            nn.BatchNorm2d(F_int)
        )

        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1,stride=1,padding=0,bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self,g,x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1+x1)
        psi = self.psi(psi)

        return x*psi

class AttentionUpSample(nn.Module):
    def __init__(self, in_channels, out_channels, F_int = None):
        super().__init__()
        if F_int is None:
              F_int = out_channels // 2 ## default in model attention gates
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.att = Attention_block(F_g=in_channels // 2, F_l=out_channels, F_int=F_int)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, g, x):
        g_up = self.up(g)
        if g_up.shape[-2:] != x.shape[-2:]:
            g_up = F.interpolate(g_up, size=x.shape[-2:], mode="bilinear", align_corners=False)        
        x_att = self.att(g=g_up, x=x)
        x_cat = torch.cat([g_up, x_att], dim=1)
        return self.conv(x_cat)
      
class Attention_Unet(nn.Module):
    def __init__(self, in_channels, num_classes, rgb_to_grey: str):
        super().__init__()

        self.rgb_to_grey = rgb_to_grey
        # Handle the two grayscale modes:
        if self.rgb_to_grey == 'learn_grey':
            self.conv_rgb_fluid = nn.Conv2d(3, 1, kernel_size=1) # learned gsl
            in_channels = 1  # after conversion, the network sees only 1 channel
        elif self.rgb_to_grey in {"none", "rgb"}:
            in_channels = 3
        elif self.rgb_to_grey in {
            "stdgreyconv", "pick_red", "pick_green", "pick_blue", "auto"}:
            in_channels = 1
        else:
            raise ValueError(f"Unknown rgb_to_grey mode: {self.rgb_to_grey}")
            
        self.down_convolution_1 = DownSample(in_channels, 64)
        self.down_convolution_2 = DownSample(64, 128)
        self.down_convolution_3 = DownSample(128, 256)
        self.down_convolution_4 = DownSample(256, 512)

        self.bottle_neck = DoubleConv(512, 1024)

        self.up_att_convolution_1 = AttentionUpSample(1024, 512)
        self.up_att_convolution_2 = AttentionUpSample(512, 256)
        self.up_att_convolution_3 = AttentionUpSample(256, 128)
        self.up_att_convolution_4 = AttentionUpSample(128, 64)

        self.out = nn.Conv2d(in_channels=64, out_channels=num_classes, kernel_size=1)

    def forward(self, x):
        input_size = x.shape[-2:]
        
        # If we have learned grayscale, pass through the learnable conv
        if self.rgb_to_grey == 'learn_grey':
            if x.size(1) != int(1):
                x = self.conv_rgb_fluid(x)

        down_1, p1 = self.down_convolution_1(x)
        down_2, p2 = self.down_convolution_2(p1)
        down_3, p3 = self.down_convolution_3(p2)
        down_4, p4 = self.down_convolution_4(p3)

        b = self.bottle_neck(p4)

        up_1 = self.up_att_convolution_1(b, down_4)
        up_2 = self.up_att_convolution_2(up_1, down_3)
        up_3 = self.up_att_convolution_3(up_2, down_2)
        up_4 = self.up_att_convolution_4(up_3, down_1)

        out = self.out(up_4)
        if out.shape[-2:] != input_size:
            out = F.interpolate(out, size=input_size, mode="bilinear", align_corners=False)        
        return out
      
## NOW FOR R2U-Net ### code is all from above directory
class conv_block(nn.Module):
    def __init__(self,ch_in,ch_out):
        super(conv_block,self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(ch_in, ch_out, kernel_size=3,stride=1,padding=1,bias=True),
            nn.BatchNorm2d(ch_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch_out, ch_out, kernel_size=3,stride=1,padding=1,bias=True),
            nn.BatchNorm2d(ch_out),
            nn.ReLU(inplace=True)
        )


    def forward(self,x):
        x = self.conv(x)
        return x

class up_conv(nn.Module):
    def __init__(self,ch_in,ch_out):
        super(up_conv,self).__init__()
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2),
            nn.Conv2d(ch_in,ch_out,kernel_size=3,stride=1,padding=1,bias=True),
		    nn.BatchNorm2d(ch_out),
			nn.ReLU(inplace=True)
        )

    def forward(self,x):
        x = self.up(x)
        return x

class Recurrent_block(nn.Module):
    def __init__(self,ch_out,t=2):
        super(Recurrent_block,self).__init__()
        self.t = t
        self.ch_out = ch_out
        self.conv = nn.Sequential(
            nn.Conv2d(ch_out,ch_out,kernel_size=3,stride=1,padding=1,bias=True),
		    nn.BatchNorm2d(ch_out),
			nn.ReLU(inplace=True)
        )

    def forward(self,x):
        for i in range(self.t):

            if i==0:
                x1 = self.conv(x)
            
            x1 = self.conv(x+x1)
        return x1
        
class RRCNN_block(nn.Module):
    def __init__(self,ch_in,ch_out,t=2):
        super(RRCNN_block,self).__init__()
        self.RCNN = nn.Sequential(
            Recurrent_block(ch_out,t=t),
            Recurrent_block(ch_out,t=t)
        )
        self.Conv_1x1 = nn.Conv2d(ch_in,ch_out,kernel_size=1,stride=1,padding=0)

    def forward(self,x):
        x = self.Conv_1x1(x)
        x1 = self.RCNN(x)
        return x+x1


class single_conv(nn.Module):
    def __init__(self,ch_in,ch_out):
        super(single_conv,self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(ch_in, ch_out, kernel_size=3,stride=1,padding=1,bias=True),
            nn.BatchNorm2d(ch_out),
            nn.ReLU(inplace=True)
        )

    def forward(self,x):
        x = self.conv(x)
        return x
      
class R2U_Net(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, t=2, rgb_to_grey: str = "rgb"):
        super().__init__()
        
        self.Maxpool = nn.MaxPool2d(kernel_size=2,stride=2)
        self.Upsample = nn.Upsample(scale_factor=2)
        
        self.rgb_to_grey = rgb_to_grey
        # Handle the two grayscale modes:
        if self.rgb_to_grey == 'learn_grey':
            self.conv_rgb_fluid = nn.Conv2d(3, 1, kernel_size=1) # learned gsl
            in_channels = 1  # after conversion, the network sees only 1 channel
        elif self.rgb_to_grey in {"none", "rgb"}:
            in_channels = 3
        elif self.rgb_to_grey in {
            "stdgreyconv", "pick_red", "pick_green", "pick_blue", "auto"}:
            in_channels = 1
        else:
            raise ValueError(f"Unknown rgb_to_grey mode: {self.rgb_to_grey}")

        self.RRCNN1 = RRCNN_block(ch_in=in_channels, ch_out=64,t=t)

        self.RRCNN2 = RRCNN_block(ch_in=64,ch_out=128,t=t)
        
        self.RRCNN3 = RRCNN_block(ch_in=128,ch_out=256,t=t)
        
        self.RRCNN4 = RRCNN_block(ch_in=256,ch_out=512,t=t)
        
        self.RRCNN5 = RRCNN_block(ch_in=512,ch_out=1024,t=t)
        

        self.Up5 = up_conv(ch_in=1024,ch_out=512)
        self.Up_RRCNN5 = RRCNN_block(ch_in=1024, ch_out=512,t=t)
        
        self.Up4 = up_conv(ch_in=512,ch_out=256)
        self.Up_RRCNN4 = RRCNN_block(ch_in=512, ch_out=256,t=t)
        
        self.Up3 = up_conv(ch_in=256,ch_out=128)
        self.Up_RRCNN3 = RRCNN_block(ch_in=256, ch_out=128,t=t)
        
        self.Up2 = up_conv(ch_in=128,ch_out=64)
        self.Up_RRCNN2 = RRCNN_block(ch_in=128, ch_out=64,t=t)

        self.Conv_1x1 = nn.Conv2d(64,out_channels,kernel_size=1,stride=1,padding=0)


    def forward(self,x):
        
        # If we have learned grayscale, pass through the learnable conv
        if self.rgb_to_grey == 'learn_grey':
            if x.size(1) != int(1):
                x = self.conv_rgb_fluid(x)

        # encoding path
        x1 = self.RRCNN1(x)

        x2 = self.Maxpool(x1)
        x2 = self.RRCNN2(x2)
        
        x3 = self.Maxpool(x2)
        x3 = self.RRCNN3(x3)

        x4 = self.Maxpool(x3)
        x4 = self.RRCNN4(x4)

        x5 = self.Maxpool(x4)
        x5 = self.RRCNN5(x5)

        # decoding + concat path
        d5 = self.Up5(x5)
        if d5.shape[-2:] != x4.shape[-2:]:
            d5 = F.interpolate(d5, size=x4.shape[-2:], mode="bilinear", align_corners=False)        
        d5 = torch.cat((x4,d5),dim=1)
        d5 = self.Up_RRCNN5(d5)
        
        d4 = self.Up4(d5)
        if d4.shape[-2:] != x3.shape[-2:]:
            d4 = F.interpolate(d4, size=x3.shape[-2:], mode="bilinear", align_corners=False)        
        d4 = torch.cat((x3,d4),dim=1)
        d4 = self.Up_RRCNN4(d4)

        d3 = self.Up3(d4)
        if d3.shape[-2:] != x2.shape[-2:]:
            d3 = F.interpolate(d3, size=x2.shape[-2:], mode="bilinear", align_corners=False)        
        d3 = torch.cat((x2,d3),dim=1)
        d3 = self.Up_RRCNN3(d3)

        d2 = self.Up2(d3)
        if d2.shape[-2:] != x1.shape[-2:]:
            d2 = F.interpolate(d2, size=x1.shape[-2:], mode="bilinear", align_corners=False)        
        d2 = torch.cat((x1,d2),dim=1)
        d2 = self.Up_RRCNN2(d2)

        d1 = self.Conv_1x1(d2)

        return d1


class ConvBNAct(nn.Module): ## ConvBNAct = Convolution --> BatchNorm --> Activation
    def __init__(self, in_ch, out_ch, k=3, p=1):
        super().__init__()
        
        Norm = nn.BatchNorm2d
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, padding=p, bias=False),
            Norm(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class DecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        # after upsample, concat with skip => in_ch + skip_ch
        self.conv1 = ConvBNAct(in_ch + skip_ch, out_ch)
        self.conv2 = ConvBNAct(out_ch, out_ch)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        x = self.conv1(x)
        x = self.conv2(x)
        return x


class ResUNet(nn.Module):
    """
    ResNet encoder + UNet decoder.
    - in_channels: 1 or 3
    - num_classes: output channels (1 for logits mask, or K for multiclass)
    """
    def __init__(
        self,
        in_channels=1,
        num_classes=1,
        backbone="resnet18",
        pretrained=True,
        rgb_to_grey: str = "rgb",
        out_channels=None,
    ):
        if out_channels is not None:
            num_classes = out_channels
            
        ## only needed if doing ResUNet
        from torchvision.models import resnet18, resnet50, ResNet18_Weights, ResNet50_Weights
        assert backbone in ("resnet18", "resnet50")


        if self.rgb_to_grey == "learn_grey":
            self.conv_rgb_fluid = nn.Conv2d(3, 1, kernel_size=1)
            in_channels = 1
        elif self.rgb_to_grey in {"none", "rgb", "rep_red", "rep_green", "rep_blue"}:
            in_channels = 3
        elif self.rgb_to_grey in {"stdgreyconv", "pick_red", "pick_green", "pick_blue", "auto"}:
            in_channels = 1
            print(f"USING {in_channels} CHANNELS")
        else:
            raise ValueError(f"Unsupported rgb_to_grey mode: {self.rgb_to_grey}")

        ## encoder  (RESNET)
        if backbone == "resnet18":
            weights = ResNet18_Weights.DEFAULT if pretrained else None
            enc = resnet18(weights=weights)
            enc_chs = [64, 64, 128, 256, 512]
        else:
            weights = ResNet50_Weights.DEFAULT if pretrained else None
            enc = resnet50(weights=weights)
            enc_chs = [64, 256, 512, 1024, 2048]

        # adapt conv for grayscale if needed
        # makes encoders and its intital weights applicable for 1 chan
        if in_channels == 1:
            old = enc.conv1
            enc.conv1 = nn.Conv2d(
                1, old.out_channels,
                kernel_size=old.kernel_size,
                stride=old.stride,
                padding=old.padding,
                bias=False
            )
            #  averaging RGB weights if greyscale or 1 channel
            if pretrained and weights is not None:
                with torch.no_grad():
                    enc.conv1.weight[:] = old.weight.mean(dim=1, keepdim=True)

        self.encoder = enc
        ## this is the decoder
        # x0: after conv1+bn+relu (H/2)
        # x1: after layer1 (H/4)  (because maxpool before layer1), x2: after layer2 (H/8), x3: after layer3 (H/16), x4: after layer4  (H/32)
        self.dec4 = DecoderBlock(in_ch=enc_chs[4], skip_ch=enc_chs[3], out_ch=256)
        self.dec3 = DecoderBlock(in_ch=256,       skip_ch=enc_chs[2], out_ch=128)
        self.dec2 = DecoderBlock(in_ch=128,       skip_ch=enc_chs[1], out_ch=64)
        self.dec1 = DecoderBlock(in_ch=64,        skip_ch=enc_chs[0], out_ch=64)

        # final up to input resolution (x0 is H/2, so one more upsample gives H)
        self.head = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, x):
        input_size = x.shape[-2:]
        if self.rgb_to_grey == "learn_grey" and x.size(1) != 1:
            x = self.conv_rgb_fluid(x)      
        # ---- encoder forward with skips ----
        # stem
        x0 = self.encoder.relu(self.encoder.bn1(self.encoder.conv1(x)))   # H/2, 64
        x1p = self.encoder.maxpool(x0)                                     # H/4
        x1 = self.encoder.layer1(x1p)                                      # H/4, 64
        x2 = self.encoder.layer2(x1)                                       # H/8, 128
        x3 = self.encoder.layer3(x2)                                       # H/16, 256
        x4 = self.encoder.layer4(x3)                                       # H/32, 512

        # ---- decoder ----
        d4 = self.dec4(x4, x3)                                             # -> H/16
        d3 = self.dec3(d4, x2)                                             # -> H/8
        d2 = self.dec2(d3, x1)                                             # -> H/4
        d1 = self.dec1(d2, x0)                                             # -> H/2

        out = F.interpolate(d1, size=input_size, mode="bilinear", align_corners=False)  # -> HxW
        out = self.head(out)                                               # logits
        return out

def build_model(implementation="Unet", in_channels=3, num_classes=1, rgb_to_grey="rgb", **kwargs):
    """Construct a segmentation model from the labels used by train.py/run.py."""
    implementation = (implementation or "Unet").strip()
    if implementation in {"Unet", "UNet", "unet"}:
        return UNet(in_channels=in_channels, num_classes=num_classes, rgb_to_grey=rgb_to_grey)
    if implementation == "small_UNet":
        return small_UNet(in_channels=in_channels, num_classes=num_classes, rgb_to_grey=rgb_to_grey)
    if implementation == "attention":
        return Attention_Unet(in_channels=in_channels, num_classes=num_classes, rgb_to_grey=rgb_to_grey)
    if implementation == "r2unet":
        return R2U_Net(in_channels=in_channels, out_channels=num_classes, t=kwargs.pop("t", 2), rgb_to_grey=rgb_to_grey)
    if implementation == "resnet18_resunet":
        return ResUNet(
            in_channels=in_channels,
            num_classes=num_classes,
            backbone="resnet18",
            rgb_to_grey=rgb_to_grey,
            **kwargs,
        )
    if implementation == "resnet50_resunet":
        return ResUNet(
            in_channels=in_channels,
            num_classes=num_classes,
            backbone="resnet50",
            rgb_to_grey=rgb_to_grey,
            **kwargs,
        )
    raise ValueError(f"Unknown model implementation: {implementation}")      
