import torch

from colors_of_meaning.infrastructure.ml.structured_lab_projector_network import (
    StructuredLabProjectorNetwork,
)


def _seeded_inputs(rows: int) -> torch.Tensor:
    return torch.randn(rows, 10, generator=torch.Generator().manual_seed(0))


class TestStructuredLabProjectorNetwork:
    def test_should_initialize_network(self) -> None:
        network = StructuredLabProjectorNetwork(input_dim=10, hidden_dim_1=8, hidden_dim_2=4, dropout_rate=0.2)

        assert isinstance(network, torch.nn.Module)

    def test_should_forward_pass_with_correct_shape(self) -> None:
        network = StructuredLabProjectorNetwork(input_dim=10, hidden_dim_1=8, hidden_dim_2=4)
        input_tensor = _seeded_inputs(2)

        output = network.forward(input_tensor)

        assert output.shape == (2, 3)

    def test_should_output_valid_lightness_range(self) -> None:
        network = StructuredLabProjectorNetwork(input_dim=10, hidden_dim_1=8, hidden_dim_2=4)
        input_tensor = _seeded_inputs(5)

        output = network.forward(input_tensor)

        assert torch.all(output[:, 0] >= 0)
        assert torch.all(output[:, 0] <= 100)

    def test_should_place_a_and_b_at_the_structured_hue_angle_and_chroma_radius(self) -> None:
        network = StructuredLabProjectorNetwork(input_dim=10, hidden_dim_1=8, hidden_dim_2=4, max_chroma=128.0)
        network.eval()
        input_tensor = _seeded_inputs(5)

        with torch.no_grad():
            output = network.forward(input_tensor)
            lightness, hue_angle, chroma = network.forward_structured(input_tensor)

        expected = torch.cat([lightness, chroma * torch.cos(hue_angle), chroma * torch.sin(hue_angle)], dim=1)
        torch.testing.assert_close(output, expected, rtol=0.0, atol=1e-4)

    def test_should_forward_structured_return_three_components(self) -> None:
        network = StructuredLabProjectorNetwork(input_dim=10, hidden_dim_1=8, hidden_dim_2=4)
        input_tensor = _seeded_inputs(3)

        components = network.forward_structured(input_tensor)

        assert [tuple(component.shape) for component in components] == [(3, 1), (3, 1), (3, 1)]

    def test_should_output_lightness_in_valid_range_from_structured(self) -> None:
        network = StructuredLabProjectorNetwork(input_dim=10, hidden_dim_1=8, hidden_dim_2=4)
        input_tensor = _seeded_inputs(5)

        lightness, _, _ = network.forward_structured(input_tensor)

        assert torch.all(lightness >= 0)
        assert torch.all(lightness <= 100)

    def test_should_output_hue_angle_in_valid_range(self) -> None:
        network = StructuredLabProjectorNetwork(input_dim=10, hidden_dim_1=8, hidden_dim_2=4)
        input_tensor = _seeded_inputs(5)

        _, hue_angle, _ = network.forward_structured(input_tensor)

        assert torch.all(hue_angle >= -torch.pi)
        assert torch.all(hue_angle <= torch.pi)

    def test_should_output_chroma_in_valid_range(self) -> None:
        network = StructuredLabProjectorNetwork(input_dim=10, hidden_dim_1=8, hidden_dim_2=4, max_chroma=100.0)
        input_tensor = _seeded_inputs(5)

        _, _, chroma = network.forward_structured(input_tensor)

        assert torch.all(chroma >= 0)
        assert torch.all(chroma <= 100.0)

    def test_should_use_custom_max_chroma(self) -> None:
        network = StructuredLabProjectorNetwork(input_dim=10, hidden_dim_1=8, hidden_dim_2=4, max_chroma=50.0)

        assert network.max_chroma == 50.0

    def test_should_give_the_hue_head_two_outputs_and_the_lightness_and_chroma_heads_one(self) -> None:
        network = StructuredLabProjectorNetwork(input_dim=10, hidden_dim_1=8, hidden_dim_2=4)

        head_widths = (
            network.lightness_head[0].out_features,
            network.hue_head.out_features,
            network.chroma_head[0].out_features,
        )

        assert head_widths == (1, 2, 1)
