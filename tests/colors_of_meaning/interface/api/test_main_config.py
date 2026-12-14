import os
from unittest.mock import patch, Mock

from assertpy import assert_that

from colors_of_meaning.interface.api.main import main
from colors_of_meaning.shared.configuration import ApplicationSettingProvider


class TestMainConfiguration:
    @patch("colors_of_meaning.interface.api.main.uvicorn.run")
    def test_should_pass_boolean_false_reload_to_uvicorn_when_packaged_properties_disable_reload(self, mock_run):
        with patch.dict(os.environ, {}, clear=True):
            main([])

        assert_that(mock_run.call_args.kwargs["reload"]).is_same_as(False)

    @patch("colors_of_meaning.interface.api.main.uvicorn.run")
    @patch("colors_of_meaning.interface.api.main.get_application_setting_provider")
    def test_should_use_reload_setting_from_configuration(self, mock_get_provider, mock_run):
        mock_provider = Mock(spec=ApplicationSettingProvider)
        mock_provider.get.side_effect = lambda key: False if key == "reload" else "0.0.0.0" if key == "host" else None
        mock_get_provider.return_value = mock_provider

        main([])

        assert_that(mock_provider.get.call_count).is_greater_than_or_equal_to(1)
        assert_that("reload" in [call[0][0] for call in mock_provider.get.call_args_list]).is_true()
        mock_run.assert_called_once()
        assert_that(mock_run.call_args.kwargs["reload"]).is_false()

    @patch("colors_of_meaning.interface.api.main.uvicorn.run")
    @patch("colors_of_meaning.interface.api.main.get_application_setting_provider")
    def test_should_use_host_setting_from_configuration(self, mock_get_provider, mock_run):
        mock_provider = Mock(spec=ApplicationSettingProvider)
        mock_provider.get.side_effect = lambda key: False if key == "reload" else "0.0.0.0" if key == "host" else None
        mock_get_provider.return_value = mock_provider

        main([])

        assert_that(mock_provider.get.call_args_list[1][0][0]).is_equal_to("host")
        assert_that(mock_run.call_args.kwargs["host"]).is_equal_to("0.0.0.0")

    @patch("colors_of_meaning.interface.api.main.uvicorn.run")
    @patch("colors_of_meaning.interface.api.main.get_application_setting_provider")
    def test_should_handle_true_reload_setting(self, mock_get_provider, mock_run):
        mock_provider = Mock(spec=ApplicationSettingProvider)
        mock_provider.get.side_effect = lambda key: True if key == "reload" else "0.0.0.0" if key == "host" else None
        mock_get_provider.return_value = mock_provider

        main([])

        assert_that(mock_provider.get.call_args_list[0][0][0]).is_equal_to("reload")
        assert_that(mock_run.call_args.kwargs["reload"]).is_true()

    @patch("colors_of_meaning.interface.api.main.uvicorn.run")
    @patch("colors_of_meaning.interface.api.main.get_application_setting_provider")
    def test_should_use_custom_host_setting(self, mock_get_provider, mock_run):
        mock_provider = Mock(spec=ApplicationSettingProvider)
        mock_provider.get.side_effect = lambda key: False if key == "reload" else "127.0.0.1" if key == "host" else None
        mock_get_provider.return_value = mock_provider

        main([])

        assert_that(mock_run.call_args.kwargs["host"]).is_equal_to("127.0.0.1")
