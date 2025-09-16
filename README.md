# Neural network hardware DSL

This repository contains a tiny domain specific language for describing neural
network accelerators and a generator that emits synthesizable SystemVerilog.

## DSL overview

A network description starts with the `network` keyword, followed by a name and
a block of statements:

```text
network SimpleMLP {
    data_width = 16;           # Optional numeric parameters
    acc_width = 32;

    input name=input_data size=4;   # Input specification

    dense name=fc1 outputs=8;       # Fully-connected layer
    activation name=relu1 type=relu;
    dense name=fc2 outputs=2;
}
```

Supported statements:

| Statement   | Description |
| ----------- | ----------- |
| `input`     | Describes the input tensor. Use `size=<n>` for 1D inputs or `dims=(channels,height,width)` for 2D feature maps. Optional fields include `name`, `data_width`, and `signed`. |
| `data_width`, `acc_width` | Global numeric parameters that control numeric precision. |
| `clock` / `reset` | Override the clock/reset port names. |
| `dense`     | Fully connected layer. Requires `outputs=<n>`. Optional parameters include `weights=<memfile>` and `biases=<memfile>` for `$readmemh` initialisation. |
| `conv2d`    | 2D convolution. Requires `out_channels=<n>` and either `kernel=(kh,kw)` or both `kernel_height`/`kernel_width`. Optional parameters: `stride`, `padding`, `weights`, `biases`. |
| `maxpool2d` | 2D max pooling. Parameters `pool` (or `kernel`), optional `stride`. |
| `activation`| Activation function applied elementwise. Supported types: `relu`, `linear`, `hard_sigmoid`. Unsupported functions pass inputs through unchanged. |

Layer statements automatically flatten intermediate tensors when necessary, so
`dense` layers can follow convolutional or pooling stages without an explicit
`flatten` command.

## Generating Verilog

Use the CLI to parse a DSL file and emit SystemVerilog:

```bash
python -m nn_hardware_dsl.cli generate examples/simple_mlp.nn -o simple_mlp.sv
```

The generator produces one module per layer (e.g. `dense_fc1`,
`activation_relu1`) and a synthesizable top-level wrapper named
`<NetworkName>_top` that wires all stages together. Dense and convolution layers
include placeholder memories for weights and biases that can be filled using
`$readmemh` or by editing the generated source.

## Examples

Example DSL files are provided in the `examples/` directory. They cover both a
small multilayer perceptron and a convolutional classifier pipeline.

## Running tests

```bash
pytest
```
