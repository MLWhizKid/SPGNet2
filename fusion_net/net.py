import torch.nn as nn
import torch
import os
import torch.nn.functional as F
from .ASM_Transformation.layer import HomogeneousShapeLayer
from .ASM_Transformation.networks import SingleShapeNetwork
import warnings
from torchvision.models import resnet18
warnings.filterwarnings("ignore",category=DeprecationWarning)
from .SGFC_block.SGFC import SGFC

class VGGBlock(nn.Module):
    def __init__(self, in_channels, middle_channels, out_channels):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(in_channels, middle_channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(middle_channels)
        self.conv2 = nn.Conv2d(middle_channels, out_channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        return out

class Decoder(nn.Module):
    def __init__(self,nb_filter = [64, 128, 256, 512,1024],num_classes=2,num_points = 128):
        super(Decoder, self).__init__()
        
        det_interp = str(os.environ.get("SPGNET_DETERMINISTIC_INTERP", "0")).strip() == "1"
        self._up_mode = "nearest" if det_interp else "bilinear"
        self._up_align_corners = None if det_interp else True

        self.conv3 = VGGBlock(nb_filter[4]+nb_filter[3], nb_filter[3], nb_filter[3])
        self.conv2 = VGGBlock(nb_filter[3]+nb_filter[2], nb_filter[2], nb_filter[2])
        self.conv1 = VGGBlock(nb_filter[2]+nb_filter[1], nb_filter[1], nb_filter[1])
        self.conv0 = VGGBlock(nb_filter[1]+nb_filter[0], nb_filter[0], nb_filter[0])

        
        #self.final_seg = nn.Conv2d(nb_filter[0]+1, num_classes, kernel_size=3,padding=1)
        self.final_seg = nn.Conv2d(nb_filter[0], num_classes, kernel_size=3,padding=1)
        
        

    def forward(self,segneck,features_encoder):#,revise2):    #ROI_feature size:bs*128,32,16,16
        # decoder_list = []
        
        if self._up_align_corners is None:
            segneck_up = F.interpolate(segneck, scale_factor=2, mode=self._up_mode)
        else:
            segneck_up = F.interpolate(segneck, scale_factor=2, mode=self._up_mode, align_corners=self._up_align_corners)
        # x3_att = self.att3(segneck_up,features_encoder[3])
        x3 = self.conv3(torch.cat([features_encoder[3], segneck_up], 1))
        #decoder_list.append(x3_1)
        
        if self._up_align_corners is None:
            x3_up = F.interpolate(x3, scale_factor=2, mode=self._up_mode)
        else:
            x3_up = F.interpolate(x3, scale_factor=2, mode=self._up_mode, align_corners=self._up_align_corners)
        # x2_att = self.att2(x3_up,features_encoder[2])
        x2 = self.conv2(torch.cat([features_encoder[2], x3_up], 1))
        #decoder_list.append(x2_2)
        
        if self._up_align_corners is None:
            x2_up = F.interpolate(x2, scale_factor=2, mode=self._up_mode)
        else:
            x2_up = F.interpolate(x2, scale_factor=2, mode=self._up_mode, align_corners=self._up_align_corners)
        # x1_att = self.att1(x2_up,features_encoder[1])
        x1 = self.conv1(torch.cat([features_encoder[1], x2_up], 1))
        #decoder_list.append(x1_3)
        
        if self._up_align_corners is None:
            x1_up = F.interpolate(x1, scale_factor=2, mode=self._up_mode)
        else:
            x1_up = F.interpolate(x1, scale_factor=2, mode=self._up_mode, align_corners=self._up_align_corners)
        # x0_att = self.att0(x1_up,features_encoder[0])
        x0 = self.conv0(torch.cat([features_encoder[0], x1_up], 1))
        #decoder_list.append(x1_3)
        
        #output_seg = self.final_seg(torch.concat([x0,revise2.unsqueeze(1)],dim=1))
        output_seg = self.final_seg(x0)
        return output_seg#,decoder_list

class SPGNet(nn.Module): 
    def __init__(
        self,
        in_channels=3,
        n_classes=2,
        img_size=256,
        shape_nclasses=3,
        n_evecs=28,
        shape_prior=None,
        number_point=0,
        prior_inject: bool = False,
        alpha_init: float = 0.0,
    ):
        super(SPGNet, self).__init__()
        self.in_channels = in_channels
        self.n_classes = n_classes
        self.prior_inject = bool(prior_inject)
        if shape_prior is None:
            self.register_buffer("shape_prior", None)
        elif torch.is_tensor(shape_prior):
            self.register_buffer("shape_prior", shape_prior)
        else:
            self.register_buffer("shape_prior", torch.as_tensor(shape_prior))
        fg_classes = max(int(n_classes) - 1, 1)
        self.prior_alpha = nn.Parameter(torch.full((fg_classes,), float(alpha_init), dtype=torch.float32))
        self._last_prior_bias_abs_mean = None
        self._last_prior_bias_abs_max = None
        self.extrator_classification = resnet18(num_classes = shape_nclasses)
        self.shapenet = SingleShapeNetwork(                                              
                        HomogeneousShapeLayer, 
                        n_dims = 2,
                        use_cpp = False,
                        img_size=img_size,
                        in_channels = in_channels,
                        norm_type= 'instance',
                        feature_extractor= False,
                        n_evecs=n_evecs
                        )
        self.corse2fine = SGFC(num_point = number_point, d_model = 64,
                                    trainable = True, return_interm_layers = True,
                                    dilation = False, nhead = 8,
                                    feedforward_dim = 1024)
        self.decoder = Decoder(nb_filter=[64, 128, 256, 512,1024],num_classes=2,num_points = number_point)

    @staticmethod
    def _splat_landmarks(lmks: torch.Tensor, out_h: int, out_w: int) -> torch.Tensor:
        bs, n_points, _ = lmks.shape
        if n_points <= 0:
            return lmks.new_zeros((bs, 1, out_h, out_w))
        xy = torch.clamp(lmks, 0.0, 1.0)
        xs = torch.round(xy[..., 0] * float(out_w - 1)).long()
        ys = torch.round(xy[..., 1] * float(out_h - 1)).long()
        idx = ys * out_w + xs
        flat = lmks.new_zeros((bs, out_h * out_w))
        flat.scatter_add_(1, idx, torch.ones_like(idx, dtype=flat.dtype))
        heat = flat.view(bs, 1, out_h, out_w)
        heat = F.avg_pool2d(heat, kernel_size=5, stride=1, padding=2)
        heat = F.avg_pool2d(heat, kernel_size=5, stride=1, padding=2)
        den = heat.amax(dim=(2, 3), keepdim=True).clamp_min(1e-6)
        return heat / den

    def _build_prior_bias(
        self,
        lmks: torch.Tensor,
        out_h: int,
        out_w: int,
        out_dtype: torch.dtype,
        mode: str = "split_halves",
    ) -> torch.Tensor:
        bs = lmks.size(0)
        fg_classes = max(int(self.n_classes) - 1, 0)
        if fg_classes <= 0:
            return lmks.new_zeros((bs, int(self.n_classes), out_h, out_w), dtype=out_dtype)
        mode = str(mode).strip().lower()
        if mode == "split_halves":
            chunks = torch.chunk(lmks, fg_classes, dim=1)
            fg_maps = [self._splat_landmarks(chunk, out_h, out_w) for chunk in chunks]
            fg_maps = torch.cat(fg_maps, dim=1)
        elif mode == "all_fg_shared":
            # Use all landmarks to build one shared foreground map, then inject equally
            # into every foreground logit channel.
            fg_map = self._splat_landmarks(lmks, out_h, out_w)
            fg_maps = fg_map.repeat(1, fg_classes, 1, 1)
        else:
            raise ValueError(
                f"Unsupported prior_bias_mode='{mode}'. Expected one of: split_halves, all_fg_shared."
            )
        fg_maps = fg_maps.to(dtype=out_dtype)
        alpha = self.prior_alpha[:fg_classes].to(device=fg_maps.device, dtype=out_dtype).view(1, fg_classes, 1, 1)
        fg_bias = fg_maps * alpha
        bg_bias = torch.zeros((bs, 1, out_h, out_w), device=fg_maps.device, dtype=out_dtype)
        return torch.cat([bg_bias, fg_bias], dim=1)

    def forward(
        self,
        x,
        seg_only: bool = False,
        prior_forward: bool = True,
        prior_mix_mode: str = "sigmoid",
        prior_inject=None,
        prior_bias_mode: str = "split_halves",
        prior_bias_use_refined: bool = True,
        inject_scale: float = 1.0,
    ):   #   shape(i): (1,1+num_component,num_pts,2)
        self._last_prior_bias_abs_mean = None
        self._last_prior_bias_abs_max = None
        if seg_only or (not prior_forward):
            _, features_encoder, segneck = self.shapenet._model(x)
            seg_logits = self.decoder(segneck, features_encoder)
            return seg_logits

        shape_logits = self.extrator_classification(x)
        shape_class = torch.sigmoid(shape_logits)
        mix_mode = str(prior_mix_mode).strip().lower()
        if mix_mode == "softmax":
            mix_weights = torch.softmax(shape_logits, dim=1)
        elif mix_mode == "uniform":
            mix_weights = torch.full_like(shape_class, 1.0 / max(shape_class.size(1), 1))
        elif mix_mode == "sigmoid":
            # Legacy behavior: independent sigmoid gates without sum-to-1 normalization.
            mix_weights = shape_class
        else:
            raise ValueError(f"Unsupported prior_mix_mode='{prior_mix_mode}'. Expected one of: sigmoid, softmax, uniform.")
        extrator = mix_weights.permute(1, 0)
        shapes = self.shape_prior
        if shapes is None:
            raise ValueError("shape_prior is None. Please provide a valid shape_prior tensor.")
        if not isinstance(shapes, torch.Tensor):
            shapes = torch.as_tensor(shapes).to(device=extrator.device)
        elif shapes.device != extrator.device:
            shapes = shapes.to(device=extrator.device)
        shapes = torch.matmul(shapes.float(), extrator.float()).permute(3, 0, 1, 2)
        mean = shapes[:,0].float()
        component = shapes[:,1:].float()
        
        lmks,features_encoder,segneck = self.shapenet(x,mean,component)
        
        corse2fine_lmks = self.corse2fine(features_encoder,lmks)
        
        seg_logits = self.decoder(segneck,features_encoder)
        use_prior_inject = self.prior_inject if prior_inject is None else bool(prior_inject)
        if use_prior_inject and int(self.n_classes) > 1:
            use_lmks = lmks
            if bool(prior_bias_use_refined):
                if isinstance(corse2fine_lmks, (list, tuple)) and len(corse2fine_lmks) > 0:
                    use_lmks = corse2fine_lmks[-1]
                elif torch.is_tensor(corse2fine_lmks):
                    use_lmks = corse2fine_lmks
            use_lmks = torch.clamp(use_lmks, 0.0, 1.0)
            prior_bias = self._build_prior_bias(
                lmks=use_lmks,
                out_h=int(seg_logits.size(2)),
                out_w=int(seg_logits.size(3)),
                out_dtype=seg_logits.dtype,
                mode=prior_bias_mode,
            )
            seg_logits = seg_logits + float(inject_scale) * prior_bias
            self._last_prior_bias_abs_mean = prior_bias[:, 1:, ...].abs().mean().detach()
            self._last_prior_bias_abs_max = prior_bias[:, 1:, ...].abs().max().detach()
        
        return shape_class,lmks,corse2fine_lmks,seg_logits
