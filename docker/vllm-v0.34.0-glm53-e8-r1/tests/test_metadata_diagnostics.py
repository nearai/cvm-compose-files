"""Run with the installed image or --source-root pointing at patched sources."""

import argparse
import ast
import contextlib
import functools
import importlib.util
import json
import logging
import subprocess
import sys
import traceback
import types
import typing
import unittest
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--source-root", type=Path)
parser.add_argument("--emit-diagnostic", action="store_true")
args, remaining = parser.parse_known_args()


def source_definitions(path, names, namespace):
    tree = ast.parse(path.read_text())
    selected = []
    for node in tree.body:
        name = getattr(node, "name", None)
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
        if name in names:
            selected.append(node)
    assert len(selected) == len(names)
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__",
                names=[ast.alias(name="annotations")],
                level=0,
            ),
            *selected,
        ],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)


def source_method(path, owner, method, namespace):
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == owner)
    node = next(
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == method
    )
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__",
                names=[ast.alias(name="annotations")],
                level=0,
            ),
            node,
        ],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace[method]


if args.source_root:
    root = args.source_root / "vllm"
    spec = importlib.util.spec_from_file_location(
        "metadata_diagnostics",
        root / "logging_utils/metadata.py",
    )
    metadata = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = metadata
    spec.loader.exec_module(metadata)
    namespace = dict(
        Logger=logging.Logger,
        logging=logging,
        MethodType=types.MethodType,
        cast=typing.cast,
        metadata_log=metadata.metadata_log,
        lru_cache=functools.lru_cache,
    )
    source_definitions(
        root / "logger.py",
        {
            "_VllmLogger",
            "_METHODS_TO_PATCH",
            "init_logger",
            "_print_debug_once",
            "_print_info_once",
            "_print_warning_once",
            "_print_error_once",
            "_should_log_with_scope",
        },
        namespace,
    )
    init_logger = namespace["init_logger"]
    dump_namespace = dict(
        contextlib=contextlib,
        EngineErrorMetadata=metadata.EngineErrorMetadata,
        logger=init_logger("vllm.logging_utils.dump_input"),
    )
    source_definitions(
        root / "logging_utils/dump_input.py",
        {
            "dump_engine_exception",
        },
        dump_namespace,
    )
    dump_engine_exception = dump_namespace["dump_engine_exception"]
    log_error_detail = source_method(
        root / "v1/engine/core.py",
        "EngineCore",
        "log_error_detail",
        dict(
            contextmanager=contextlib.contextmanager,
            dump_engine_exception=dump_engine_exception,
        ),
    )
else:
    from vllm.logger import init_logger
    from vllm.logging_utils import metadata
    from vllm.logging_utils.dump_input import dump_engine_exception
    from vllm.v1.engine.core import EngineCore

    root = Path(sys.modules["vllm"].__file__).parent
    log_error_detail = EngineCore.log_error_detail


class Unformattable:
    def __repr__(self):
        raise AssertionError("request object formatted")

    __str__ = __repr__


class Capture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records = []
        self.output = []

    def emit(self, record):
        self.records.append(record.__dict__.copy())
        self.output.append(self.format(record))


class DiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.logger = init_logger("vllm.metadata_test")
        self.capture = Capture()
        self.logger.handlers = [self.capture]
        self.logger.propagate = False
        self.logger.setLevel(logging.DEBUG)
        self.dump_logger = init_logger("vllm.logging_utils.dump_input")
        self.old_handlers = self.dump_logger.handlers[:]
        self.old_level = self.dump_logger.level
        self.old_propagate = self.dump_logger.propagate
        self.dump_logger.handlers = [self.capture]
        self.dump_logger.propagate = False
        self.dump_logger.setLevel(logging.ERROR)

    def tearDown(self):
        self.logger.handlers = []
        self.dump_logger.handlers = self.old_handlers
        self.dump_logger.setLevel(self.old_level)
        self.dump_logger.propagate = self.old_propagate

    def assert_safe(self):
        self.assertTrue(self.capture.output)
        for record in self.capture.records:
            self.assertEqual(record["args"], ())
            self.assertIsNone(record["exc_info"])
            self.assertIsNone(record["exc_text"])
            self.assertIsNone(record["stack_info"])
            self.assertNotIn("request", record)
            json.loads(record["msg"])
        text = "\n".join(self.capture.output)
        self.assertNotIn("SYNTHETIC_", text)
        self.assertNotIn("990001", text)
        self.assertNotIn("990002", text)

    def test_request_fields_and_output_ids(self):
        request = types.SimpleNamespace(
            prompt_token_ids=[990001, 990002],
            prefill_token_ids=[990001, 990002],
            sampling_params=types.SimpleNamespace(
                stop=["SYNTHETIC_STOP"],
                bad_words=["SYNTHETIC_BAD_WORD"],
                structured_outputs={"json": {"description": "SYNTHETIC_SCHEMA"}},
            ),
            output_text="SYNTHETIC_OUTPUT",
        )
        scheduler = types.SimpleNamespace(
            scheduled_new_reqs=[request],
            scheduled_cached_reqs=types.SimpleNamespace(req_ids=["SYNTHETIC_ID"]),
            total_num_scheduled_tokens=2,
            scheduled_spec_decode_tokens={"SYNTHETIC_ID": [990001, 990002]},
        )
        dump_engine_exception(Unformattable(), scheduler, Unformattable())

        self.assert_safe()
        event = json.loads(self.capture.records[-1]["msg"])
        self.assertEqual(event["event"], "engine_execution_error")
        self.assertEqual(event["new_requests"], 1)
        self.assertEqual(event["cached_requests"], 1)
        self.assertEqual(event["scheduled_tokens"], 2)

    def test_no_request_representation(self):
        scheduler = types.SimpleNamespace(
            scheduled_new_reqs=[Unformattable()],
            scheduled_cached_reqs=types.SimpleNamespace(req_ids=[Unformattable()]),
            total_num_scheduled_tokens=2,
        )
        dump_engine_exception(Unformattable(), scheduler, Unformattable())
        self.assert_safe()

    def test_first_handler_receives_only_metadata(self):
        for level in (logging.WARNING, logging.ERROR, logging.CRITICAL):
            self.logger.log(
                level,
                Unformattable(),
                Unformattable(),
                extra={"request": "SYNTHETIC_EXTRA"},
                stack_info=True,
            )
        self.assert_safe()
        self.assertEqual(
            [record["levelno"] for record in self.capture.records],
            [logging.WARNING, logging.ERROR, logging.CRITICAL],
        )

    def test_chained_exception_notes_and_lower_level_exc_info(self):
        try:
            try:
                raise ValueError("SYNTHETIC_CAUSE")
            except ValueError as cause:
                error = RuntimeError("SYNTHETIC_EXCEPTION")
                error.add_note("SYNTHETIC_NOTE")
                raise error from cause
        except RuntimeError:
            self.logger.exception("SYNTHETIC_MESSAGE")
            self.logger.info("SYNTHETIC_INFO", exc_info=True)
        self.assert_safe()
        self.assertEqual(
            [json.loads(record["msg"])["exception_class"] for record in self.capture.records],
            ["RuntimeError", "RuntimeError"],
        )

    def test_unknown_exception_class_and_explicit_exc_info(self):
        error = type("SYNTHETIC_CLASS", (Exception,), {})("SYNTHETIC_MESSAGE")
        self.logger.error("SYNTHETIC_MESSAGE", exc_info=error)
        self.logger.error("SYNTHETIC_MESSAGE", exc_info=(type(error), error, None))
        self.assert_safe()
        self.assertEqual(
            [json.loads(record["msg"])["exception_class"] for record in self.capture.records],
            ["Exception", "Exception"],
        )

    def test_metadata_types_are_checked(self):
        self.logger.error(
            metadata.EngineErrorMetadata(
                new_requests="SYNTHETIC_COUNT",
                cached_requests=Unformattable(),
                scheduled_tokens=[990001, 990002],
            )
        )
        self.assert_safe()
        self.assertEqual(
            set(json.loads(self.capture.records[-1]["msg"])),
            {"event", "exception_class"},
        )

    def test_broken_scheduler_still_emits(self):
        dump_engine_exception(Unformattable(), object(), Unformattable())
        self.assert_safe()
        self.assertEqual(
            json.loads(self.capture.records[-1]["msg"])["event"],
            "engine_execution_error",
        )

    def test_engine_exception_boundary(self):
        engine = types.SimpleNamespace(
            vllm_config=Unformattable(),
            scheduler=types.SimpleNamespace(make_stats=lambda: Unformattable()),
        )
        try:
            with log_error_detail(engine, object()):
                raise ValueError("SYNTHETIC_ENGINE_EXCEPTION")
        except RuntimeError as error:
            text = "".join(traceback.format_exception(error))
            self.assertEqual(str(error), "Model execution failed")
            self.assertNotIn("SYNTHETIC_ENGINE_EXCEPTION", text)
        else:
            self.fail("engine exception was swallowed")
        self.assert_safe()

    def test_fresh_process(self):
        command = [sys.executable, str(Path(__file__).resolve()), "--emit-diagnostic"]
        if args.source_root:
            command += ["--source-root", str(args.source_root)]
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        output = result.stdout + result.stderr
        self.assertIn("vllm_diagnostic", output)
        self.assertNotIn("SYNTHETIC_", output)

    def test_information_logging_is_unchanged(self):
        self.logger.info("Ready: %d", 2)
        self.assertEqual(self.capture.output, ["Ready: 2"])

    def test_reinitialization_and_error_once(self):
        logger = init_logger("vllm.metadata_test")
        logger.error_once("SYNTHETIC_ONCE", scope="process")
        self.assert_safe()

    def test_worker_failure_response_and_async_output(self):
        class AsyncOutput:
            def get_output(self):
                raise ValueError("SYNTHETIC_ASYNC_OUTPUT")

            def get_kv_connector_output(self):
                return None

        class KVError(Exception):
            def __init__(self, message, kv_connector_output):
                super().__init__(message)
                self.kv_connector_output = kv_connector_output

        worker_class = types.SimpleNamespace(
            ResponseStatus=types.SimpleNamespace(
                FAILURE=1,
                SUCCESS=2,
                FAILURE_WITH_KV_OUTPUT=3,
            )
        )
        enqueue = source_method(
            root / "v1/executor/multiproc_executor.py",
            "WorkerProc",
            "enqueue_output",
            dict(
                AsyncModelRunnerOutput=AsyncOutput,
                ExceptionWithKVConnectorOutput=KVError,
                WorkerProc=worker_class,
                logger=self.logger,
            ),
        )
        responses = []
        worker = types.SimpleNamespace(
            worker_response_mq=types.SimpleNamespace(enqueue=responses.append)
        )
        enqueue(worker, ValueError("SYNTHETIC_WORKER_EXCEPTION"))
        enqueue(worker, AsyncOutput())
        self.assertEqual(responses, [(1, "Worker execution failed")] * 2)
        self.assert_safe()

        connector = types.SimpleNamespace(is_empty=lambda: False)
        asynchronous = AsyncOutput()
        asynchronous.get_kv_connector_output = lambda: connector
        enqueue(worker, asynchronous)
        self.assertEqual(responses[-1], (3, connector))

        success = object()
        enqueue(worker, success)
        self.assertEqual(responses[-1], (2, success))


if __name__ == "__main__":
    if args.emit_diagnostic:
        logger = init_logger("vllm.metadata_child")
        logger.handlers = [logging.StreamHandler()]
        logger.propagate = False
        logger.setLevel(logging.ERROR)
        try:
            raise ValueError("SYNTHETIC_CHILD_EXCEPTION")
        except ValueError:
            logger.exception("SYNTHETIC_CHILD_MESSAGE")
    else:
        unittest.main(argv=[sys.argv[0], *remaining])
