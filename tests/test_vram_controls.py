# SPDX-FileCopyrightText: Lada Authors
# SPDX-License-Identifier: AGPL-3.0

import importlib
import io
import json
import logging
import sys
import tempfile
import unittest
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from dataclasses import replace
from enum import IntFlag
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, Mock, patch


ROOT = Path(__file__).resolve().parents[1]
OOM_HELP = (
    'If you run out of GPU memory, lower --max-clip-length or --detection-batch-size, '
    'use --fp16 on a supported GPU, and try again. If you use NVIDIA VFX, try turning it off. '
    'These settings are not a VRAM limit.'
)


# Model only the GObject semantics needed here. Real notification delivery and
# widget interactions are covered in the packaged GTK smoke test, not these tests.
class ParamFlags(IntFlag):
    READWRITE = 1
    EXPLICIT_NOTIFY = 2


class HeadlessObject:
    def __init__(self):
        self._handlers = {}
        self._notify_depth = 0
        self._pending_notifications = {}

    def connect(self, signal, callback):
        self._handlers.setdefault(signal, []).append(callback)

    def set_property(self, name, value):
        setattr(self, name.replace('-', '_'), value)

    def get_property(self, name):
        return getattr(self, name.replace('-', '_'))

    def notify(self, name):
        if self._notify_depth:
            self._pending_notifications[name] = None
        else:
            for callback in self._handlers.get('notify::' + name, ()):
                callback(self, SimpleNamespace(name=name))

    def freeze_notify(self):
        self._notify_depth += 1

    def thaw_notify(self):
        self._notify_depth -= 1
        if not self._notify_depth:
            names = reversed(tuple(self._pending_notifications))
            self._pending_notifications.clear()
            for name in names:
                self.notify(name)


def gobject_property(*, flags=ParamFlags.READWRITE, **_kwargs):
    def decorate(getter):
        def setter(set_value):
            def set_and_notify(instance, value):
                set_value(instance, value)
                if not flags & ParamFlags.EXPLICIT_NOTIFY:
                    instance.notify(getter.__name__.replace('_', '-'))
            return property(getter, set_and_notify)
        return SimpleNamespace(setter=setter)
    return decorate


def identity_decorator(**_kwargs):
    return lambda item: item


class HeadlessTemplate:
    __new__ = staticmethod(lambda cls, **kwargs: identity_decorator(**kwargs))
    Child = object
    Callback = staticmethod(identity_decorator)


class HeadlessDevice:
    def __init__(self, name):
        self.type = name.type if isinstance(name, HeadlessDevice) else name.split(':')[0]


def fake_module(name, **attrs):
    module = ModuleType(name)
    vars(module).update(attrs)
    return module


class VramControlsTests(unittest.TestCase):
    def setUp(self):
        # Use real feature modules imported under their package names. Only
        # package bootstraps and dependencies unavailable in plain CI are fakes.
        dependencies = {}
        for name in ('lada', 'lada.cli', 'lada.gui', 'lada.gui.config', 'lada.gui.watch', 'lada.utils'):
            dependencies[name] = fake_module(name, __path__=[str(ROOT.joinpath(*name.split('.')))])

        def stub(module_name, **attrs):
            dependencies[module_name] = fake_module(module_name, **attrs)

        self.preset = SimpleNamespace(name='headless', encoder_name='libx264', encoder_options='')
        self.detector_weights = SimpleNamespace(name='v4-fast', path='detector.pt')
        self.restorer_weights = SimpleNamespace(name='basicvsrpp-v1.2', path='restorer.pth')
        dependencies['lada'].LOG_LEVEL = logging.WARNING
        dependencies['lada'].VERSION = 'test'
        dependencies['lada'].ModelFiles = SimpleNamespace(
            get_detection_models=lambda: [self.detector_weights],
            get_restoration_models=lambda: [self.restorer_weights],
            get_detection_model_by_name=lambda name: self.detector_weights if name == 'v4-fast' else None,
            get_restoration_model_by_name=lambda name: self.restorer_weights if name == 'basicvsrpp-v1.2' else None,
        )
        self.metadata = SimpleNamespace(
            video_file='watch.mp4', video_width=640, video_height=360, video_fps_exact=30,
            time_base=1, duration=10, start_pts=0, variable_frame_rate=False,
        )
        dependencies['lada.utils'].__dict__.update(dict.fromkeys(
            ('VideoMetadata', 'ImageTensor', 'MaskTensor', 'Image', 'Box', 'Pad'), object
        ))
        stub('torch', device=HeadlessDevice,
             cuda=SimpleNamespace(is_available=lambda: False))
        stub('cv2')
        stub('numpy', ndarray=object)
        stub('tqdm', tqdm=Mock(name='tqdm'))
        stub('wcwidth', wcswidth=len)
        stub('lada.utils.os_utils', get_default_torch_device=lambda: 'cuda:0',
             gpu_has_fp16_acceleration=lambda: False)
        stub('lada.utils.video_utils', VideoMetadata=object, EncodingPreset=object, VideoWriter=object,
             get_default_preset_name=lambda: self.preset.name, get_encoding_presets=lambda: [self.preset],
             get_video_meta_data=Mock(return_value=self.metadata))
        stub('lada.utils.audio_utils', combine_audio_video_files=Mock())
        for name in ('image_utils', 'mask_utils', 'visualization_utils'):
            stub(f'lada.utils.{name}')
        stub('lada.utils.box_utils', box_overlap=Mock())
        stub('lada.utils.scene_utils', crop_to_box_v3=Mock())
        stub('lada.utils.ultralytics_utils', convert_yolo_box=Mock(), convert_yolo_mask_tensor=Mock(),
             UltralyticsResults=object)
        stub('lada.models.yolo.yolo11_segmentation_model', Yolo11SegmentationModel=object)
        stub('gi')
        stub('gi.repository', GLib=SimpleNamespace(),
             GObject=SimpleNamespace(Object=HeadlessObject, Property=gobject_property, ParamFlags=ParamFlags,
                                     Signal=identity_decorator, TYPE_PYOBJECT=object),
             Adw=SimpleNamespace(StyleManager=object, HeaderBar=object, ViewSwitcher=object, ViewStack=object,
                                 ColorScheme=SimpleNamespace(DEFAULT=0, FORCE_LIGHT=1, FORCE_DARK=2)),
             Gtk=SimpleNamespace(Template=HeadlessTemplate, Widget=HeadlessObject, Picture=object, Box=object,
                                 Button=object, Stack=object, ToggleButton=object),
             Gio=SimpleNamespace(File=object), Gst=SimpleNamespace(),
             Gdk=SimpleNamespace(Paintable=object, Rectangle=object), Graphene=SimpleNamespace())
        stub('lada.gui.utils', get_available_gpus=lambda: [('cuda:0', 'Test GPU')],
             is_device_available=lambda name: name == 'cuda:0', validate_file_name_pattern=lambda _: True,
             translate_ui_xml=lambda path: path.read_text(encoding='utf-8'))
        for name, classes in (
            ('config.config_sidebar', ('ConfigSidebar',)), ('config.no_gpu_banner', ('NoGpuBanner',)),
            ('watch.gstreamer_pipeline_manager', ('PipelineManager', 'PipelineState')),
            ('watch.headerbar_files_drop_down', ('HeaderbarFilesDropDown',)),
            ('watch.overlay_elements_controller', ('OverlayElementsController',)),
            ('watch.seek_preview_popover', ('SeekPreviewPopover',)), ('watch.timeline', ('Timeline',)),
            ('shortcuts', ('ShortcutsManager',)),
        ):
            stub(f'lada.gui.{name}', **dict.fromkeys(classes, object))

        # Explicitly attach stubs to their parents; Python does not do this for
        # children inserted directly into sys.modules instead of being imported.
        for name, module in dependencies.items():
            parent, _, attr = name.rpartition('.')
            if parent in dependencies:
                setattr(dependencies[parent], attr, module)
        self.enterContext(patch.dict(sys.modules, dependencies))
        self.config_module = importlib.import_module('lada.gui.config.config')
        self.cli = importlib.import_module('lada.cli.main')
        translate = lambda message: message
        vars(self.cli)['_'] = vars(self.cli.utils)['_'] = translate
        self.restorer_module = importlib.import_module('lada.restorationpipeline.frame_restorer')
        self.detector_module = importlib.import_module('lada.restorationpipeline.mosaic_detector')
        self.provider_module = importlib.import_module('lada.gui.frame_restorer_provider')
        self.watch_module = importlib.import_module('lada.gui.watch.watch_view')
        self.video_utils = dependencies['lada.utils.video_utils']
        self.work_dir = Path(self.enterContext(tempfile.TemporaryDirectory(dir=ROOT / 'tests')))
        self.config_path = self.work_dir / 'lada.conf'
        self.enterContext(patch.object(self.config_module.Config, 'get_config_file_path', return_value=self.config_path))

    def config(self):
        return self.config_module.Config(Mock(name='style_manager'))

    def saved_json(self):
        return json.loads(self.config_path.read_text(encoding='utf-8'))

    def options(self, **kwargs):
        return self.provider_module.FrameRestorerOptions(
            'basicvsrpp-v1.2', 'v4-fast', self.metadata, 'cuda:0', 180, False, False, False, False, **kwargs,
        )

    def test_shared_validator_rejects_non_builtin_ints(self):
        try:
            vram_controls = importlib.import_module('lada.restorationpipeline.vram_controls')
        except ModuleNotFoundError as error:
            self.fail(str(error))

        class IntSubclass(int):
            pass

        value = 181
        self.assertIs(vram_controls.validate_vram_int(value, 20, 600), value)
        for invalid in (19, 601, True, False, None, 181.0, '181', IntSubclass(181)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                vram_controls.validate_vram_int(invalid, 20, 600)

    def test_pipeline_package_does_not_eagerly_import_torch_or_yolo(self):
        source = ROOT / 'lada/restorationpipeline/__init__.py'
        spec = importlib.util.spec_from_file_location('isolated_pipeline', source)
        package = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {'torch': None, 'lada.models.yolo.yolo11_segmentation_model': None}):
            try:
                spec.loader.exec_module(package)
            except ImportError as error:
                self.fail(f'Pipeline package imported an optional dependency: {error}')
        self.assertTrue(callable(package.load_models))

    def test_cli_defaults_and_fp16_overrides(self):
        for supported in (True, False):
            with self.subTest(supported=supported), patch.object(self.cli, 'gpu_has_fp16_acceleration', return_value=supported):
                parser = self.cli.setup_argparser()
                defaults = parser.parse_args([])
                self.assertEqual(defaults.max_clip_length, 180)
                self.assertEqual(getattr(defaults, 'detection_batch_size', None), 4)
                self.assertIs(defaults.fp16, supported)
                self.assertIs(parser.parse_args(['--device', 'cpu', '--fp16']).fp16, True)
                self.assertIs(parser.parse_args(['--no-fp16']).fp16, False)
                help_text = ' '.join(parser.format_help().split())
                self.assertIn('--max-clip-length FRAMES Maximum number of frames per restoration clip (20 to 600). '
                              'Longer clips can improve temporal stability but use more VRAM and can delay playback '
                              'or seeking. (default: 180)', help_text)
                self.assertIn('--detection-batch-size FRAMES Number of frames processed together by the mosaic detector '
                              '(1 to 8). Larger batches may improve throughput but use more VRAM. (default: 4)', help_text)
                self.assertTrue(help_text.endswith(OOM_HELP))

    def test_cli_inclusive_bounds_and_non_step_value(self):
        parser = self.cli.setup_argparser()
        for clip, batch in ((20, 1), (600, 8), (181, 4)):
            with self.subTest(clip=clip, batch=batch), redirect_stderr(io.StringIO()) as errors:
                try:
                    args = parser.parse_args(['--max-clip-length', str(clip), '--detection-batch-size', str(batch)])
                except SystemExit:
                    self.fail(errors.getvalue())
                self.assertEqual((args.max_clip_length, args.detection_batch_size), (clip, batch))

    def test_cli_rejects_invalid_integer_options(self):
        for flag, bounds, values in (
            ('--max-clip-length', '20 to 600', ('19', '601', '180.0', 'abc')),
            ('--detection-batch-size', '1 to 8', ('0', '9', '4.0', 'true')),
        ):
            for text in values:
                with (self.subTest(flag=flag, text=text), patch.object(self.cli, 'load_models') as load,
                      patch.object(sys, 'argv', ['lada', '--input', 'missing.mp4', flag, text]),
                      redirect_stderr(io.StringIO()) as errors, redirect_stdout(io.StringIO())):
                    with self.assertRaises(SystemExit) as caught:
                        self.cli.main()
                    self.assertEqual(caught.exception.code, 2)
                    self.assertIn(f'argument {flag}: expected an integer from {bounds}', errors.getvalue())
                    load.assert_not_called()

    def test_config_defaults_and_legacy_file(self):
        config = self.config()
        config.load_config()
        self.assertEqual(config.max_clip_duration, 180)
        self.assertEqual(getattr(config, 'detection_batch_size', None), 4)
        self.config_path.write_text(json.dumps({'max_clip_duration': 400, 'mute_audio': True}), encoding='utf-8')
        legacy = self.config()
        with self.assertNoLogs(self.config_module.logger, level='WARNING'):
            legacy.load_config()
        self.assertEqual((legacy.max_clip_duration, legacy.detection_batch_size), (400, 4))
        self.assertIs(legacy.mute_audio, True)
        data = self.saved_json()
        self.assertEqual((data['max_clip_duration'], data['detection_batch_size']), (400, 4))
        self.assertIs(data['mute_audio'], True)

    def test_config_invalid_values_fall_back_independently(self):
        for key, invalid_values, expected in (
            ('max_clip_duration', (19, 601, True, None, '181', 180.0), (180, 7)),
            ('detection_batch_size', (0, 9, True, None, '7', 4.0), (181, 4)),
        ):
            for invalid in invalid_values:
                with self.subTest(key=key, invalid=invalid):
                    values: dict[str, object] = dict(max_clip_duration=181, detection_batch_size=7, mute_audio=True)
                    values[key] = invalid
                    self.config_path.write_text(json.dumps(values), encoding='utf-8')
                    config = self.config()
                    with self.assertLogs(self.config_module.logger, level='WARNING') as warnings:
                        config.load_config()
                    self.assertTrue(any(key in message for message in warnings.output))
                    data = self.saved_json()
                    self.assertEqual((config.max_clip_duration, config.detection_batch_size), expected)
                    self.assertEqual((data['max_clip_duration'], data['detection_batch_size']), expected)
                    self.assertIs(type(data['max_clip_duration']), int)
                    self.assertIs(type(data['detection_batch_size']), int)
                    self.assertIs(config.mute_audio, True)

    def test_config_save_load_and_reset(self):
        config = self.config()
        for clip, batch in ((20, 1), (600, 8), (181, 8)):
            config.max_clip_duration = clip
            config.detection_batch_size = batch
            data = self.saved_json()
            self.assertEqual((data.get('max_clip_duration'), data.get('detection_batch_size')), (clip, batch))
            self.assertIs(type(data['max_clip_duration']), int)
            self.assertIs(type(data['detection_batch_size']), int)
        loaded = self.config()
        loaded.load_config()
        self.assertEqual((loaded.max_clip_duration, loaded.detection_batch_size), (181, 8))
        notifications = []
        for name in ('max-clip-duration', 'detection-batch-size'):
            loaded.connect('notify::' + name, lambda cfg, spec: notifications.append(
                (spec.name, cfg.max_clip_duration, cfg.detection_batch_size)
            ))
        loaded.reset_to_default_values()
        self.assertEqual((loaded.max_clip_duration, loaded.detection_batch_size), (180, 4))
        self.assertCountEqual(notifications, [('max-clip-duration', 180, 4), ('detection-batch-size', 180, 4)])
        data = self.saved_json()
        self.assertEqual((data['max_clip_duration'], data['detection_batch_size']), (180, 4))

    def test_config_setters_save_and_notify_only_on_valid_change(self):
        config = self.config()
        for key, valid, invalid_values in (
            ('max_clip_duration', 181, (True, 601, 19, '181', None, 181.0)),
            ('detection_batch_size', 8, (True, 9, 0, '8', None, 8.0)),
        ):
            with self.subTest(key=key), patch.object(config, 'save', wraps=config.save) as save:
                signal = Mock(side_effect=lambda cfg, spec: self.assertEqual(self.saved_json().get(key), valid))
                config.connect('notify::' + key.replace('_', '-'), signal)
                setattr(config, key, valid)
                save.assert_called_once_with()
                signal.assert_called_once()
                self.assertEqual(signal.call_args.args[1].name, key.replace('_', '-'))
                save.reset_mock()
                signal.reset_mock()
                setattr(config, key, valid)
                for invalid in invalid_values:
                    with self.subTest(invalid=invalid), self.assertLogs(self.config_module.logger, level='WARNING'):
                        setattr(config, key, invalid)
                    self.assertEqual(getattr(config, key), valid)
                    self.assertIs(type(getattr(config, key)), int)
                save.assert_not_called()
                signal.assert_not_called()

    def test_cli_forwards_batch_to_each_restorer(self):
        files = [str(self.work_dir / f'{name}.mp4') for name in ('one', 'two')]
        for file in files:
            Path(file).touch()
        args = ['lada', '--input', str(self.work_dir), '--device', 'cpu', '--encoder', 'libx264',
                '--temporary-directory', str(self.work_dir), '--max-clip-length', '181',
                '--detection-batch-size', '8', '--fp16']
        empty_restorer = MagicMock()
        with (patch.object(sys, 'argv', args), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as errors,
              patch.object(self.cli, 'load_models', return_value=('detector', 'restorer', 'zero')) as load,
              patch.object(self.cli, 'process_video_file', wraps=self.cli.process_video_file) as process,
              patch.object(self.cli, 'FrameRestorer', return_value=empty_restorer) as restore,
              patch.object(self.cli.utils, 'Progressbar'),
              patch.object(self.cli, 'create_video_writer', return_value=nullcontext(Mock()))):
            try:
                self.cli.main()
            except SystemExit:
                self.fail(errors.getvalue())
        load.assert_called_once()
        self.assertIs(load.call_args.args[-2], True)
        self.assertCountEqual([(call.kwargs['input_path'], call.kwargs['detection_batch_size'])
                               for call in process.call_args_list], [(file, 8) for file in files])
        self.assertCountEqual([(call.args[1], call.args[2], call.kwargs['detection_batch_size'])
                               for call in restore.call_args_list], [(file, 181, 8) for file in files])

    def test_restorer_forwards_detector_batch_size(self):
        def restore(clip, **kwargs):
            return self.restorer_module.FrameRestorer(
                'cpu', 'watch.mp4', clip, 'basicvsrpp-v1.2', 'detector', 'restorer', 'zero', **kwargs,
            )

        with patch.object(self.restorer_module, 'MosaicDetector', wraps=self.detector_module.MosaicDetector) as detector:
            for clip, kwargs, batch in ((180, {}, 4), (600, {'detection_batch_size': 1}, 1),
                                        (20, {'detection_batch_size': 8}, 8)):
                with self.subTest(clip=clip, batch=batch):
                    try:
                        restorer = restore(clip, **kwargs)
                    except TypeError as error:
                        self.fail(str(error))
                    self.assertEqual(restorer.mosaic_detector.batch_size, batch)
                    self.assertEqual(detector.call_args.kwargs.get('batch_size'), batch)
                    self.assertEqual(restorer.mosaic_detector.max_clip_length, clip)
        for clip, batch in ((19, 4), (601, 4), (True, 4), (180, 0), (180, 9), (180, True), (180, 4.0)):
            with (self.subTest(clip=clip, batch=batch), patch.object(self.video_utils, 'get_video_meta_data') as probe,
                  patch.object(self.restorer_module, 'PipelineQueue') as queue):
                try:
                    with self.assertRaises(ValueError):
                        restore(clip, detection_batch_size=batch)
                except TypeError as error:
                    self.fail(str(error))
                probe.assert_not_called()
                queue.assert_not_called()

    def test_detector_feeder_emits_short_final_batch(self):
        frames = list(range(10))
        reader = SimpleNamespace(frames=lambda: iter((frame, frame * 2) for frame in frames))
        model = SimpleNamespace(preprocess=tuple)
        detector = self.detector_module.MosaicDetector(model, self.metadata, None, None, None, batch_size=8)
        with patch.object(self.video_utils, 'VideoReader', create=True, return_value=nullcontext(reader)):
            detector._frame_feeder_worker()
        batches = [detector.frame_feeder_queue.get_nowait() for _ in range(3)]
        self.assertEqual(batches[:2], [(tuple(frames[:8]), frames[:8], 0), (tuple(frames[8:]), frames[8:], 8)])
        self.assertIs(batches[2], self.detector_module.EOF_MARKER)
        self.assertTrue(detector.frame_feeder_queue.empty())

    def test_options_builder_preserves_batch_and_model_cache(self):
        provider = self.provider_module.FrameRestorerProvider()
        builder = self.provider_module.FrameRestorerOptionsBuilder
        initial = self.options()
        self.assertEqual(getattr(initial, 'detection_batch_size', None), 4)
        with (patch.object(self.provider_module, 'load_models', return_value=('detector', 'restorer', 'zero')) as load,
              patch.object(self.provider_module, 'FrameRestorer', side_effect=lambda *a, **kw: object()) as restore):
            provider.init(initial)
            first = provider.get()
            self.assertEqual(restore.call_args.kwargs['detection_batch_size'], 4)
            with_batch = builder(initial).detection_batch_size(8).build()
            provider.init(with_batch)
            second = provider.get()
            self.assertIsNot(second, first)
            self.assertEqual(restore.call_args.kwargs['detection_batch_size'], 8)
            cloned = builder(with_batch).max_clip_length(181).build()
            self.assertEqual(cloned.detection_batch_size, 8)
            provider.init(cloned)
            self.assertIsNot(provider.get(), second)
            self.assertEqual(restore.call_args.args[2], 181)
            self.assertEqual(restore.call_args.kwargs['detection_batch_size'], 8)
            load.assert_called_once()
            provider.init(replace(cloned, fp16_enabled=True))
            provider.get()
            self.assertEqual(load.call_count, 2)
            self.assertIs(load.call_args.kwargs['fp16'], True)
            provider.init(replace(cloned, fp16_enabled=True, device='cpu'))
            provider.get()
            self.assertEqual(load.call_count, 3)
            self.assertEqual(load.call_args.args[0].type, 'cpu')

    def test_provider_explicit_export_options_are_isolated_from_watch(self):
        provider = self.provider_module.FrameRestorerProvider()
        watch = self.options()
        self.assertTrue(hasattr(watch, 'detection_batch_size'), 'Watch options must carry the detection batch')
        provider.init(watch)
        new_watch = replace(watch, max_clip_length=250, detection_batch_size=2)
        export = replace(watch, video_metadata=SimpleNamespace(video_file='export.mp4'), device='cuda:1',
                         max_clip_length=600, detection_batch_size=8, vfx=self.provider_module.VfxOptions(scale=2))
        models = iter((('export-detector', 'export-restorer', 'zero'), ('watch-detector', 'watch-restorer', 'reflect')))

        def load(*args, **kwargs):
            provider.init(new_watch)
            return next(models)

        with (patch.object(self.provider_module, 'load_models', side_effect=load) as load_models,
              patch.object(self.provider_module, 'FrameRestorer') as restore):
            provider.get(options=export)
            restore.assert_called_once_with('cuda:1', 'export.mp4', 600, 'basicvsrpp-v1.2', 'export-detector',
                                            'export-restorer', 'zero', False, output_device='cuda:1', detection_batch_size=8)
            self.assertIs(provider.options, new_watch)
            provider.get()
            self.assertEqual(load_models.call_count, 2)
            self.assertEqual(restore.call_args.args, ('cuda:0', 'watch.mp4', 250, 'basicvsrpp-v1.2', 'watch-detector',
                                                      'watch-restorer', 'reflect', False))
            self.assertEqual(restore.call_args.kwargs, dict(output_device=None, detection_batch_size=2))

    def test_watch_reset_restarts_once_with_final_options(self):
        config = self.config()
        config.max_clip_duration = 181
        config.detection_batch_size = 8
        watch_class = self.watch_module.WatchView
        watch = watch_class.__new__(watch_class)
        HeadlessObject.__init__(watch)
        watch.pipeline_manager = None
        prior = replace(self.options(gpu_output=True), max_clip_length=181)
        if hasattr(prior, 'detection_batch_size'):
            prior = replace(prior, detection_batch_size=8)
        else:
            prior.detection_batch_size = 8
        watch._frame_restorer_options = prior
        watch._video_preview_init_done = True
        watch._view_stack = SimpleNamespace(props=SimpleNamespace(visible_child_name='watch'))
        watch._config = config
        watch._buffer_queue_min_thresh_time = 0
        watch._buffer_queue_min_thresh_time_auto_min = 2.0
        watch._buffer_queue_min_thresh_time_auto_max = 8.0
        watch._buffer_queue_min_thresh_time_auto = 181 / 30
        watch.update_gst_buffers = Mock()
        restarts = []

        def reset():
            options = watch.frame_restorer_options
            restarts.append((options.max_clip_length, getattr(options, 'detection_batch_size', None)))
            watch._video_preview_init_done = False

        watch.reset_appsource_worker = reset
        watch.setup_config_signal_handlers()
        config.reset_to_default_values()
        self.assertEqual(restarts, [(180, 4)])
        self.assertEqual(watch.frame_restorer_options, replace(prior, max_clip_length=180, detection_batch_size=4))
        self.assertIs(watch.frame_restorer_options.video_metadata, self.metadata)
        self.assertEqual(watch.buffer_queue_min_thresh_time_auto, 6.0)

    def _configured_vfx_watch(self, config):
        # Shared headless Watch rig for the T4-nit VFX cases: visible, initialized,
        # mock restart that records options and clears the initialized flag.
        watch_class = self.watch_module.WatchView
        watch = watch_class.__new__(watch_class)
        HeadlessObject.__init__(watch)
        watch.pipeline_manager = None
        prior = replace(self.options(gpu_output=True), max_clip_length=181,
                        detection_batch_size=8,
                        vfx=self.watch_module.VfxOptions(scale=2, denoise='MEDIUM',
                                                         multiplier=1, quality='HIGH',
                                                         frame_quality='MEDIUM'))
        watch._frame_restorer_options = prior
        watch._video_preview_init_done = True
        watch._view_stack = SimpleNamespace(props=SimpleNamespace(visible_child_name='watch'))
        watch._config = config
        watch._buffer_queue_min_thresh_time = 0
        watch._buffer_queue_min_thresh_time_auto_min = 2.0
        watch._buffer_queue_min_thresh_time_auto_max = 8.0
        watch._buffer_queue_min_thresh_time_auto = 181 / 30
        watch.update_gst_buffers = Mock()
        restarts = []

        def reset():
            options = watch.frame_restorer_options
            restarts.append((options.max_clip_length, getattr(options, 'detection_batch_size', None)))
            watch._video_preview_init_done = False

        watch.reset_appsource_worker = reset
        return watch, prior, restarts

    def test_watch_reset_restarts_once_with_final_options_vfx_preview(self):
        # T4 nit companion: reset-restarts-once with VFX preview enabled and
        # VFX-carrying prior options. Reset turns preview off, so the rebuilt
        # options must drop the stale VfxOptions (vfx=None) and still restart
        # exactly once with the final integers.
        config = self.config()
        config.vfx_preview_enabled = True
        config.vfx_scale = 2
        config.vfx_denoise = 'MEDIUM'
        config.max_clip_duration = 181
        config.detection_batch_size = 8
        watch, prior, restarts = self._configured_vfx_watch(config)
        watch.setup_config_signal_handlers()
        config.reset_to_default_values()
        self.assertEqual(restarts, [(180, 4)])
        self.assertEqual(watch.frame_restorer_options,
                         replace(prior, max_clip_length=180, detection_batch_size=4, vfx=None))
        self.assertIsNone(watch.frame_restorer_options.vfx)
        self.assertIs(watch.frame_restorer_options.video_metadata, self.metadata)
        self.assertEqual(watch.buffer_queue_min_thresh_time_auto, 6.0)

    def test_watch_batched_change_keeps_single_restart_via_vfx_equality(self):
        # T4 nit companion: pin that the setter equality guard short-circuits
        # repeated notifications while options carry VfxOptions. Reset rebuilds
        # with vfx=None (preview resets off), so the VfxOptions-to-VfxOptions
        # comparison only occurs for batched changes with preview still enabled;
        # without value equality every deferred notification would reassign the
        # options and could restart the restorer again on thaw.
        config = self.config()
        config.vfx_preview_enabled = True
        config.vfx_scale = 2
        config.vfx_denoise = 'MEDIUM'
        config.max_clip_duration = 181
        config.detection_batch_size = 8
        watch, prior, restarts = self._configured_vfx_watch(config)
        watch.setup_config_signal_handlers()
        # Batched integer changes under frozen notifications, preview still on:
        # every deferred handler run rebuilds options carrying a fresh
        # VfxOptions instance built from the same config.
        config.freeze_notify()
        config.max_clip_duration = 180
        config.detection_batch_size = 4
        config.thaw_notify()
        self.assertEqual(restarts, [(180, 4)])
        final = watch.frame_restorer_options
        self.assertEqual(final, replace(prior, max_clip_length=180, detection_batch_size=4))
        self.assertEqual(final.vfx, self.watch_module.VfxOptions.from_config(config))
        self.assertIs(final.video_metadata, self.metadata)
        self.assertEqual(watch.buffer_queue_min_thresh_time_auto, 6.0)
        # Equality-guard pin: an equal-but-distinct assignment carrying a fresh
        # VfxOptions instance must be a no-op — no restart, no reassignment.
        watch.frame_restorer_options = replace(final, vfx=self.watch_module.VfxOptions(
            scale=2, denoise='MEDIUM', multiplier=1, quality='HIGH', frame_quality='MEDIUM'))
        self.assertIs(watch.frame_restorer_options, final)
        self.assertEqual(restarts, [(180, 4)])
