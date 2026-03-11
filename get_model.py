from model.SimCLR import SimCLR_ViT
from model.SpatialMAE import SpatialMAE
from model.SS_MAE import SS_MAE
from model.HSIMAE import HSIMAE,HSIMAE_lp
from model.TMAC import TMAC
from model.FactoFormer import FactoFormerMIM, FactoFormerDownstream
from model.MSG import MSG


def get_model(args):
    if args.model == 'MSG':
        model = MSG(
            mode=args.mode,
            channel_number=args.channel_num,
            img_size=args.crop_size,
            patch_size=args.patch_size,
            encoder_dim=args.encoder_dim,
            encoder_depth=args.encoder_depth,
            encoder_heads=args.head,
            decoder_dim=args.decoder_dim,
            decoder_depth=args.decoder_depth,
            decoder_heads=args.head,
            mlp_ratio=args.mlp_ratio,
            mask_ratio=args.mask_ratio,
            mask_ratio_contrast=args.mask_ratio_contrast,
            group_size=args.group_size,
            balance_lambda=args.balance_lambda,
            num_classes=args.num_classes,
            pretrained_path=args.weights_path
        )
    elif args.model == 'SpatialMAE':
        model = SpatialMAE(
            mode=args.mode,
            channel_number=args.channel_num,
            img_size=args.crop_size,
            patch_size=args.patch_size,
            encoder_dim=args.encoder_dim,
            encoder_depth=args.encoder_depth,
            encoder_heads=args.head,
            decoder_dim=args.decoder_dim,
            decoder_depth=args.decoder_depth,
            decoder_heads=args.head,
            mlp_ratio=args.mlp_ratio,
            mask_ratio=args.mask_ratio,
            num_classes=args.num_classes,
            pretrained_path=args.weights_path
        )
    elif args.model == 'SimCLR':
        model = SimCLR_ViT(
            mode=args.mode,
            in_channels=args.channel_num,
            img_size=args.crop_size,
            patch_size=args.patch_size,
            encoder_dim=args.encoder_dim,
            encoder_depth=args.encoder_depth,
            encoder_heads=args.head,
            projector_out=args.encoder_dim,
            mlp_ratio=args.mlp_ratio,
            temperature=args.contrastive_temp,
            num_classes=args.num_classes,
            pretrained_path=args.weights_path
        )
    elif args.model == 'SS-MAE':
        model = SS_MAE(
            mode=args.mode,
            channel_number=args.channel_num,
            img_size=args.crop_size,
            patch_size=args.patch_size,
            encoder_dim=args.encoder_dim,
            encoder_depth=args.encoder_depth,
            encoder_heads=args.head,
            decoder_dim=args.decoder_dim,
            decoder_depth=args.decoder_depth,
            decoder_heads=args.head,
            mlp_ratio=args.mlp_ratio,
            mask_ratio=args.mask_ratio,
            num_classes=args.num_classes,
            pretrained_path=args.weights_path
        )
    elif args.model == 'HSIMAE':
        if args.mode == 'pretrain':
            model = HSIMAE(
                img_size=args.crop_size,
                patch_size=args.patch_size,
                embed_dim=args.encoder_dim,
                depth=args.encoder_depth,
                num_heads=args.head,
                bands=args.channel_num,
                b_patch_size=args.channel_num // 4,
                s_depth=args.encoder_depth // 2,
                mlp_ratio=args.mlp_ratio
            )
        else:
            model = HSIMAE_lp(
                mode=args.mode,
                img_size=args.crop_size,
                patch_size=args.patch_size,
                embed_dim=args.encoder_dim,
                depth=args.encoder_depth,
                num_heads=args.head,
                bands=args.channel_num,
                b_patch_size=args.channel_num // 4,
                s_depth=args.encoder_depth // 2,
                mlp_ratio=args.mlp_ratio,
                num_class=args.num_classes,
                pretrained_path=args.weights_path
            )
    elif args.model == 'TMAC':
        model = TMAC(
            mode=args.mode,
            channel_number=args.channel_num,
            img_size=args.crop_size,
            patch_size=args.patch_size,
            encoder_dim=args.encoder_dim,
            encoder_depth=args.encoder_depth,
            encoder_heads=args.head,
            decoder_dim=args.decoder_dim,
            decoder_depth=args.decoder_depth,
            decoder_heads=args.head,
            mlp_ratio=args.mlp_ratio,
            mask_ratio=args.mask_ratio,
            num_classes=args.num_classes,
            proj_dim=args.encoder_dim,
            pretrained_path=args.weights_path
        )
    elif args.model == 'FactoFormerSpa':
        model = FactoFormerMIM(
            mode='spatial',
            channel_number=args.channel_num,
            img_size=args.crop_size,
            patch_size=args.patch_size,
            encoder_dim=args.encoder_dim,
            encoder_depth=args.encoder_depth,
            encoder_heads=args.head,
            mlp_ratio=args.mlp_ratio,
            mask_ratio=args.mask_ratio,
        )
    elif args.model == 'FactoFormerSpe':
        model = FactoFormerMIM(
            mode='spectral',
            channel_number=args.channel_num,
            img_size=args.crop_size,
            patch_size=args.patch_size,
            encoder_dim=int(args.encoder_dim/2),
            encoder_depth=args.encoder_depth,
            encoder_heads=args.head,
            mlp_ratio=args.mlp_ratio,
            mask_ratio=args.mask_ratio,
        )
    elif args.model == 'FactoFormerDown':
        model = FactoFormerDownstream(
            mode=args.mode,
            channel_number=args.channel_num,
            img_size=args.crop_size,
            patch_size=args.patch_size,
            spatial_encoder_dim=args.encoder_dim,
            spatial_encoder_depth=args.encoder_depth,
            spatial_encoder_heads=args.head,
            spectral_encoder_dim=int(args.encoder_dim / 2),
            spectral_encoder_depth=args.encoder_depth,
            spectral_encoder_heads=args.head,
            spatial_pretrained_path=args.spatial_pretrained_path,
            spectral_pretrained_path=args.spectral_pretrained_path,
            num_classes=args.num_classes,
        )
    else:
        raise KeyError("{} model is not supported yet".format(args.model))
    return model
