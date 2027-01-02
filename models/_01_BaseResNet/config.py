"""每组实验只写相对基线的改动。字典里放模块类，创建模型时再实例化。"""

if __package__:
    from . import M01_resnet, M02_decoder, M03_skip, M04_head
else:  # 直接运行 model.py
    import M01_resnet, M02_decoder, M03_skip, M04_head

TrialConfig_00 = {
    "Encoder": M01_resnet.ResNet34,
    "Decoder": M02_decoder.Decoder_00,
    "Skip": M03_skip.Skip_00,
    "Head": M04_head.Head_00,
}

TrialConfig_01 = TrialConfig_00 | {"Decoder": M02_decoder.Decoder_01}
TrialConfig_02 = TrialConfig_00 | {"Skip": M03_skip.Skip_01}
TrialConfig_03 = TrialConfig_00 | {"Head": M04_head.Head_01}
TrialConfig_04 = TrialConfig_00 | {
    "Decoder": M02_decoder.Decoder_01,
    "Skip": M03_skip.Skip_01,
    "Head": M04_head.Head_01,
}
