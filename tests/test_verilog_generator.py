from nn_hardware_dsl.dsl_parser import parse_network
from nn_hardware_dsl.verilog_generator import VerilogGenerator


def _generate(text: str) -> str:
    spec = parse_network(text)
    generator = VerilogGenerator(spec)
    return generator.generate()


def test_generate_dense_network():
    text = """
    network Example {
        data_width = 8;
        acc_width = 16;
        input name=input size=3;
        dense name=fc1 outputs=4;
        activation name=relu1 type=relu;
        dense name=fc2 outputs=2;
    }
    """
    verilog = _generate(text)
    assert "module dense_fc1" in verilog
    assert "module activation_relu1" in verilog
    assert "module dense_fc2" in verilog
    assert "module Example_top" in verilog
    assert "assign valid_out" in verilog
    assert "output_data" in verilog


def test_conv_pipeline_generates_shapes():
    text = """
    network ConvNet {
        clock name=core_clk;
        reset name=core_rst;
        input name=image dims=(1,6,6);
        conv2d name=conv1 out_channels=2 kernel=(3,3) stride=1 padding=1;
        maxpool2d name=pool1 pool=2 stride=2;
        dense name=fc outputs=4;
    }
    """
    verilog = _generate(text)
    assert "module conv2d_conv1" in verilog
    assert "module maxpool2d_pool1" in verilog
    assert "module dense_fc" in verilog
    # Output size after pooling: channels=2, height=3, width=3 -> flattened to 18 inputs.
    assert "localparam int INPUTS = 18" in verilog
    assert "input  logic core_clk" in verilog
    assert "input  logic core_rst" in verilog
    assert ".clk(core_clk)" in verilog
