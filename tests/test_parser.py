from nn_hardware_dsl.dsl_parser import parse_network


def test_parse_simple_network():
    text = """
    network Example {
        data_width = 12;
        acc_width = 24;
        input name=input size=4;
        dense name=fc1 outputs=8;
        activation name=relu1 type=relu;
        dense name=fc2 outputs=2;
    }
    """
    spec = parse_network(text)
    assert spec.name == "Example"
    assert spec.data_width == 12
    assert spec.acc_width == 24
    assert spec.input_spec is not None
    assert spec.input_spec.size == 4
    assert len(spec.layers) == 3
    assert spec.layers[0].layer_type == "dense"
    assert spec.layers[1].params["type"] == "relu"


def test_parse_conv_network():
    text = """
    network Conv {
        input name=input dims=(1,8,8);
        conv2d name=conv1 out_channels=2 kernel=(3,3) stride=1 padding=1;
        maxpool2d name=pool1 pool=2 stride=2;
    }
    """
    spec = parse_network(text)
    assert spec.input_spec is not None
    assert spec.input_spec.shape == (1, 8, 8)
    assert len(spec.layers) == 2
    assert spec.layers[0].layer_type == "conv2d"
    assert spec.layers[1].layer_type == "maxpool2d"
