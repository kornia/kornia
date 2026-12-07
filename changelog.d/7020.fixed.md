`DenseSIFTDescriptor` now exports with the dynamo ONNX exporter (`torch.onnx.export(..., dynamo=True)`); its descriptor clipping used mixed integer and float bounds, which the exporter rejected.
