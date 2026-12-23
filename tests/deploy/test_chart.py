"""What the Helm chart renders from `catalog/`, checked with `helm template`."""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

from model_service.composition.catalog import SECTIONS
from model_service.control_plane.catalog_mount import MountedCatalog
from model_service.providers.empaia.ead.apps import pipeline_app
from model_service.providers.empaia.ead.vocabulary import VIEWER_CONFIG_KEY
from model_service.providers.empaia.section import EMPAIA
from tests.support.catalogs import load_catalog
from tests.support.paths import RATIONAI_TEST


REPO = Path(__file__).resolve().parents[2]
CHART = REPO / "deploy" / "helm"
CATALOG = REPO / "catalog"
TEST_VALUES = CHART / "environments" / "rationai-test" / "values.yaml"
SENSITIVE_VALUES = CHART / "environments" / "sensitive-cluster" / "values.yaml"
FAKE_SECRETS = Path(__file__).parent / "fake-secrets.yaml"
# What sensitive-cluster leaves for whoever installs it to fill in.
SENSITIVE_PLACEHOLDERS = {
    "rayImage.tag": "t",
    "rayGpuImage.tag": "t",
    "controlPlane.image.tag": "t",
    "secrets.huggingface.token": "hf",
}
BASE_VALUES = CHART / "values.yaml"
# rationai-test deploys every catalog model and the pipelines its values name.
TEST_MODELS = tuple(sorted(load_catalog(CATALOG).models))
TEST_PIPELINES = tuple(
    yaml.safe_load(TEST_VALUES.read_text(encoding="utf-8"))["pipelines"]
)

pytestmark = pytest.mark.skipif(shutil.which("helm") is None, reason="needs helm")


def render(
    *values: Path, chart: Path = CHART, **settings: object
) -> dict[tuple[str, str], Any]:
    """Render the chart and index its objects by kind and name.

    Args:
        values: Values files, in order.
        chart: The chart to render.
        settings: `--set-json` overrides by key.

    Returns:
        Every rendered object, keyed by `(kind, metadata.name)`.
    """
    command = ["helm", "template", "model-service", str(chart)]
    for path in values:
        command += ["-f", str(path)]
    if TEST_VALUES in values:
        command += ["-f", str(FAKE_SECRETS)]
    for key, value in settings.items():
        command += ["--set-json", f"{key}={json.dumps(value)}"]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    objects = [o for o in yaml.safe_load_all(result.stdout) if o]
    return {(o["kind"], o["metadata"]["name"]): o for o in objects}


def applications(objects: dict[tuple[str, str], Any]) -> dict[str, Any]:
    """The Serve applications of the rendered RayService, by name."""
    service = objects[("RayService", "model-service")]
    config = yaml.safe_load(service["spec"]["serveConfigV2"])
    return {app["name"]: app for app in config["applications"]}


def catalog_data(objects: dict[tuple[str, str], Any]) -> dict[str, Any]:
    """The control plane's catalog ConfigMap, each key decoded from JSON."""
    data = objects[("ConfigMap", "model-service-model-catalog")]["data"]
    return {key: json.loads(text) for key, text in data.items()}


def sensitive(**settings: object) -> dict[tuple[str, str], Any]:
    """Render sensitive-cluster with its placeholders filled in."""
    return render(SENSITIVE_VALUES, chart=CHART, **SENSITIVE_PLACEHOLDERS, **settings)


def test_sensitive_cluster_names_each_placeholder_it_needs() -> None:
    for key in SENSITIVE_PLACEHOLDERS:
        filled = {k: v for k, v in SENSITIVE_PLACEHOLDERS.items() if k != key}
        with pytest.raises(subprocess.CalledProcessError) as failed:
            render(SENSITIVE_VALUES, chart=CHART, **filled)
        assert f"{key} is required" in failed.value.stderr


def test_a_release_needs_an_environment() -> None:
    with pytest.raises(subprocess.CalledProcessError) as failed:
        render(workers=["runner"])

    assert "environment is required" in failed.value.stderr


@pytest.mark.parametrize("environment", ["rationai-test", "sensitive-cluster"])
def test_an_environment_serves_every_model_on_the_generic_host_and_one_runner(
    environment: str,
) -> None:
    apps = applications(
        render(TEST_VALUES) if environment == "rationai-test" else sensitive()
    )

    assert set(apps) == {*load_catalog(CATALOG).models, "pipeline-runner"}
    assert {
        app["import_path"] for app in apps.values() if app["name"] != "pipeline-runner"
    } == {"model_service.model_host.serve:app"}


def test_the_control_plane_catalog_carries_the_deployed_models() -> None:
    data = catalog_data(render(TEST_VALUES))
    catalog = load_catalog(CATALOG, RATIONAI_TEST)
    entries = catalog.models
    pipelines = catalog.pipelines

    assert data["catalog.json"] == {
        "models": {model_id: entries[model_id].declaration for model_id in TEST_MODELS},
        "pipelines": {
            pipeline_id: pipelines[pipeline_id].declaration
            for pipeline_id in TEST_PIPELINES
        },
    }
    # The catalog is all the control plane reads.
    assert set(data) == {"catalog.json"}


def test_the_control_plane_reads_the_rendered_catalog(tmp_path: Path) -> None:
    data = render(TEST_VALUES)[("ConfigMap", "model-service-model-catalog")]["data"]
    for name, text in data.items():
        (tmp_path / name).write_text(text, encoding="utf-8")

    catalog = MountedCatalog(tmp_path, SECTIONS)

    rendered = json.loads(data["catalog.json"])
    assert sorted(catalog.resolved.models) == sorted(rendered["models"])
    assert sorted(catalog.resolved.pipelines) == sorted(rendered["pipelines"])
    assert catalog.resolved.pipelines["prostate-cancer"].offer(EMPAIA) is not None


def test_the_rendered_catalog_keeps_the_order_of_viewer_layers(tmp_path: Path) -> None:
    # Helm sorts mapping keys, so only a list carries the order. A mask that
    # clips the heatmap does so only above it.
    data = render(TEST_VALUES)[("ConfigMap", "model-service-model-catalog")]["data"]
    (tmp_path / "catalog.json").write_text(data["catalog.json"], encoding="utf-8")
    pipelines = MountedCatalog(tmp_path, SECTIONS).resolved.pipelines

    app = pipeline_app(pipelines["prostate-cancer"])

    viewer = json.loads(app.global_configuration[VIEWER_CONFIG_KEY])
    assert list(viewer["outputs"]) == ["probability_mask", "background_mask"]


def test_an_environment_deploys_a_named_subset_or_none() -> None:
    none = render(TEST_VALUES, models=[], pipelines=[])
    named = render(
        TEST_VALUES,
        models=["prostate-classifier-1"],
        pipelines=["prostate-cancer"],
    )

    assert not {"prostate-classifier-1", "pipeline-runner"} & set(applications(none))
    assert catalog_data(none)["catalog.json"] == {"models": {}, "pipelines": {}}
    assert "prostate-classifier-1" in applications(named)


def test_a_named_model_without_a_file_fails_the_render() -> None:
    with pytest.raises(subprocess.CalledProcessError) as failed:
        render(TEST_VALUES, models=["no-such-model"])

    assert "no-such-model" in failed.value.stderr


def test_catalog_changes_reach_the_control_plane_without_rolling_it() -> None:
    api = render(TEST_VALUES)[("Deployment", "model-service-control-plane")]
    pod = api["spec"]["template"]
    container = pod["spec"]["containers"][0]
    (mount,) = [m for m in container["volumeMounts"] if m["name"] == "model-catalog"]
    (volume,) = [v for v in pod["spec"]["volumes"] if v["name"] == "model-catalog"]
    env = {e["name"]: e.get("value") for e in container["env"]}
    assert "annotations" not in pod["metadata"]
    # kubelet updates a ConfigMap volume in place only without subPath or items.
    assert "subPath" not in mount
    assert "items" not in volume["configMap"]
    assert env["MODEL_CATALOG_DIR"] == mount["mountPath"]


def test_one_pipeline_runner_serves_the_deployed_pipelines() -> None:
    values = yaml.safe_load(TEST_VALUES.read_text(encoding="utf-8"))
    sizing = values["pipelineRunner"]
    # The environment's userConfig merges over the chart's.
    base = yaml.safe_load(BASE_VALUES.read_text(encoding="utf-8"))
    user_config = {**base["pipelineRunner"]["userConfig"], **sizing["userConfig"]}
    actor = {
        **sizing["deployment"]["ray_actor_options"],
        "resources": {"pipeline_runner": 1},
    }

    runner = applications(render(TEST_VALUES))["pipeline-runner"]

    assert runner == {
        "name": "pipeline-runner",
        "route_prefix": "/pipelines",
        "import_path": "model_service.composition.pipeline_runner:app",
        "deployments": [
            {
                "name": "PipelineRunner",
                **sizing["deployment"],
                "ray_actor_options": actor,
                "user_config": {
                    "shared_storage_roots": ["/mnt/shared"],
                    **user_config,
                },
            }
        ],
    }


def test_the_runner_takes_the_runs_the_control_plane_sends_it() -> None:
    for objects in (render(TEST_VALUES), sensitive()):
        [runner] = applications(objects)["pipeline-runner"]["deployments"]
        autoscaling = runner["autoscaling_config"]
        api = objects[("Deployment", "model-service-control-plane")]
        (container,) = api["spec"]["template"]["spec"]["containers"]
        env = {e["name"]: e.get("value") for e in container["env"]}

        assert autoscaling["target_ongoing_requests"] <= runner["max_ongoing_requests"]
        seats = runner["max_ongoing_requests"] * autoscaling["max_replicas"]
        assert int(env["RUNNER_SEATS"]) == seats
        assert runner["max_queued_requests"] >= seats


def test_a_runner_queue_shorter_than_its_seats_fails_the_render() -> None:
    with pytest.raises(subprocess.CalledProcessError) as failed:
        render(
            TEST_VALUES,
            chart=CHART,
            **{"pipelineRunner.deployment.max_queued_requests": 1},
        )

    assert "max_queued_requests" in failed.value.stderr


def test_sensitive_cluster_deploys_every_pipeline() -> None:
    data = catalog_data(sensitive())

    assert set(data["catalog.json"]["pipelines"]) == set(
        load_catalog(CATALOG).pipelines
    )


def test_a_named_pipeline_without_a_file_fails_the_render() -> None:
    with pytest.raises(subprocess.CalledProcessError) as failed:
        render(TEST_VALUES, pipelines=["no-such-pipeline"])

    assert "no-such-pipeline" in failed.value.stderr


@pytest.mark.parametrize("environment", ["rationai-test", "sensitive-cluster"])
def test_each_app_fits_only_the_worker_group_meant_for_it(environment: str) -> None:
    # The autoscaler's own reading of each worker group, rayStartParams quoting included.
    kuberay = pytest.importorskip("ray.autoscaler._private.kuberay.autoscaling_config")
    objects = render(TEST_VALUES) if environment == "rationai-test" else sensitive()
    service = objects[("RayService", "model-service")]
    groups = {
        group["groupName"]: kuberay._get_ray_resources_from_group_spec(group, False)
        for group in service["spec"]["rayClusterConfig"]["workerGroupSpecs"]
    }
    [gpu_group] = [name for name, resources in groups.items() if resources.get("GPU")]

    for app in applications(objects).values():
        [deployment] = app["deployments"]
        actor = deployment["ray_actor_options"]
        needs = {
            "CPU": actor["num_cpus"],
            "GPU": actor.get("num_gpus", 0),
            "memory": actor["memory"],
            **actor.get("resources", {}),
        }
        fits = {
            name
            for name, resources in groups.items()
            if all(resources.get(key, 0) >= amount for key, amount in needs.items())
        }
        if app["name"] == "pipeline-runner":
            assert fits == {"runner-workers"}
        elif needs["GPU"]:
            assert fits == {gpu_group}, app["name"]
        else:
            assert fits == {"cpu-model-workers"}, app["name"]


@pytest.mark.parametrize("environment", ["rationai-test", "sensitive-cluster"])
def test_the_runner_workers_keep_tmpdir_on_an_empty_dir(environment: str) -> None:
    # Stitched maps live in TMPDIR; on the container's own layer they'd fill the node.
    objects = render(TEST_VALUES) if environment == "rationai-test" else sensitive()
    groups = objects[("RayService", "model-service")]["spec"]["rayClusterConfig"][
        "workerGroupSpecs"
    ]
    [group] = [g for g in groups if g["groupName"] == "runner-workers"]
    spec = group["template"]["spec"]
    [container] = spec["containers"]
    [tmpdir] = [e["value"] for e in container["env"] if e["name"] == "TMPDIR"]
    [mount] = [m for m in container["volumeMounts"] if m["mountPath"] == tmpdir]
    [volume] = [v for v in spec["volumes"] if v["name"] == mount["name"]]

    assert "emptyDir" in volume


def test_a_model_without_a_gpu_is_placed_on_cpu_model_workers(tmp_path: Path) -> None:
    chart = tmp_path / "helm"
    shutil.copytree(CHART, chart)
    (chart / "catalog" / "models" / "cpu-head.yaml").write_text(
        "loader: {use: local, path: /w/classifier.onnx}\n"
        "runtime: {use: onnx, tensorrt: false}\n"
        "input: {type: image, shape: [3, 224, 224], mpp: 0.5}\n"
        "output: {type: scores, shape: [1, 1, 1]}\n"
        "batching: {max_size: 64, wait_s: 0.01}\n"
        "resources: {cpus: 1, memory_gib: 1}\n",
        encoding="utf-8",
    )

    apps = applications(
        render(
            SENSITIVE_VALUES,
            chart=chart,
            **SENSITIVE_PLACEHOLDERS,
            models=["cpu-head", "virchow2"],
            pipelines=[],
        )
    )

    def resources(model_id: str) -> dict[str, Any]:
        options = apps[model_id]["deployments"][0]["ray_actor_options"]
        return dict(options.get("resources", {}))

    assert resources("cpu-head") == {"cpu_model": 1}
    assert resources("virchow2") == {}


def test_the_release_owns_its_database_caches_and_secrets() -> None:
    objects = render(TEST_VALUES)

    assert {
        ("PersistentVolumeClaim", "model-service-postgres-data"),
        ("Deployment", "model-service-postgres"),
        ("Service", "model-service-postgres"),
        ("PersistentVolumeClaim", "model-service-trt-cache"),
        ("PersistentVolumeClaim", "model-service-hf-cache"),
        ("Secret", "model-service-db"),
        ("Secret", "model-service-huggingface"),
        ("Secret", "model-service-mlflow"),
    } <= set(objects)
    # Uninstalling or renaming never deletes data or the generated credentials.
    for key in [k for k in objects if k[0] == "PersistentVolumeClaim"] + [
        ("Secret", "model-service-db")
    ]:
        annotations = objects[key]["metadata"].get("annotations", {})
        assert annotations.get("helm.sh/resource-policy") == "keep", key


def test_generated_database_values_fit_what_the_control_plane_reads() -> None:
    data = render(TEST_VALUES)[("Secret", "model-service-db")]["stringData"]

    key = base64.b64decode(data["provider-context-key"], altchars=b"-_", validate=True)
    assert len(key) == 32
    assert data["database-url"] == (
        f"postgresql://model_service:{data['postgres-password']}"
        "@model-service-postgres:5432/model_service"
    )


def test_a_model_on_embeddings_deploys_without_the_model_it_reads(
    tmp_path: Path,
) -> None:
    chart = tmp_path / "helm"
    shutil.copytree(CHART, chart)
    (chart / "catalog" / "models" / "tissue-classifier.yaml").write_text(
        "loader: {use: local, path: /w/classifier.onnx}\n"
        "runtime: {use: onnx, tensorrt: false}\n"
        "input: {type: embedding, shape: [2, 1280]}\n"
        "output: {type: scores, shape: [7, 1, 1]}\n"
        "batching: {max_size: 64, wait_s: 0.01}\n"
        "resources: {cpus: 1, memory_gib: 1}\n",
        encoding="utf-8",
    )

    apps = applications(
        render(
            SENSITIVE_VALUES,
            chart=chart,
            **SENSITIVE_PLACEHOLDERS,
            models=["tissue-classifier"],
            pipelines=[],
        )
    )

    user_config = apps["tissue-classifier"]["deployments"][0]["user_config"]
    assert set(user_config) == {"id", "declaration", "cache_root"}


def test_a_pipeline_naming_an_undeployed_model_fails_the_render() -> None:
    with pytest.raises(subprocess.CalledProcessError) as failed:
        render(
            TEST_VALUES,
            models=["virchow2"],
            pipelines=["prostate-cancer"],
        )

    assert "prostate-cancer" in failed.value.stderr
    assert "prostate-classifier-1" in failed.value.stderr


def test_the_control_plane_writes_pixelmaps_without_re_owning_the_claim() -> None:
    objects = render(TEST_VALUES)
    pod = objects[("Deployment", "model-service-control-plane")]["spec"]["template"][
        "spec"
    ]
    container = pod["containers"][0]
    env = {e["name"]: e.get("value") for e in container["env"]}
    slides = [m for m in container["volumeMounts"] if m["name"] == "empaia-slides"]

    assert "fsGroup" not in pod["securityContext"]
    # Still group 1000, so the shared outputs stay writable.
    assert pod["securityContext"]["supplementalGroups"] == [1000]
    assert container["securityContext"]["runAsUser"] == 1000
    assert {
        "name": "empaia-slides",
        "persistentVolumeClaim": {"claimName": "test-data-storage-pvc"},
    } in pod["volumes"]
    assert {
        "name": "empaia-slides",
        "mountPath": "/data/Projects",
        "readOnly": True,
    } in slides
    assert {
        "name": "empaia-slides",
        "mountPath": "/mnt/empaia-pixelmaps",
        "subPath": "empaia/pixelmaps",
    } in slides
    assert env["PIXELMAP_DIRECT_WRITE_ENABLED"] == "true"
    assert env["PIXELMAP_DIRECT_WRITE_DATA_PATH"] == "/mnt/empaia-pixelmaps"


# An installation with slides on two claims, and pixelmapd's store in one of them.
TWO_SLIDE_CLAIMS: dict[str, Any] = {
    "empaia.slideVolume": {"existingClaim": "", "mountPath": ""},
    "empaia.slideVolumes": [
        {
            "name": "projects",
            "existingClaim": "projects-rw",
            "mountPath": "/data/Projects",
        },
        {"name": "data", "existingClaim": "data-ro", "mountPath": "/data/Data"},
    ],
    "empaia.slideRoot": "/data",
    "empaia.pixelmapDirectWrite": {
        "enabled": True,
        "existingClaim": "projects-rw",
        "subPath": "empaia/pixelmaps",
    },
}


def test_slides_on_several_claims_are_mounted_under_one_root() -> None:
    objects = render(TEST_VALUES, **TWO_SLIDE_CLAIMS)
    pod = objects[("Deployment", "model-service-control-plane")]["spec"]["template"][
        "spec"
    ]
    container = pod["containers"][0]
    env = {e["name"]: e.get("value") for e in container["env"]}
    volumes = {v["name"]: v for v in pod["volumes"]}
    mounts = [m for m in container["volumeMounts"] if m["name"].startswith("empaia-")]

    assert env["EMPAIA_SLIDE_ROOT"] == "/data"
    assert volumes["empaia-slides-projects"]["persistentVolumeClaim"] == {
        "claimName": "projects-rw"
    }
    assert volumes["empaia-slides-data"]["persistentVolumeClaim"] == {
        "claimName": "data-ro",
        "readOnly": True,
    }
    assert {
        "name": "empaia-slides-projects",
        "mountPath": "/data/Projects",
        "readOnly": True,
    } in mounts
    assert {
        "name": "empaia-slides-data",
        "mountPath": "/data/Data",
        "readOnly": True,
    } in mounts
    # pixelmapd's claim is a slide volume already: the pixelmap mount shares it.
    assert {
        "name": "empaia-slides-projects",
        "mountPath": "/mnt/empaia-pixelmaps",
        "subPath": "empaia/pixelmaps",
    } in mounts
    assert "empaia-pixelmaps" not in volumes
    groups = objects[("RayService", "model-service")]["spec"]["rayClusterConfig"][
        "workerGroupSpecs"
    ]
    # The runner alone reads slides.
    [spec] = [
        group["template"]["spec"]
        for group in groups
        if "empaia-slides-data"
        in {v["name"] for v in group["template"]["spec"].get("volumes", [])}
    ]
    worker = {v["name"]: v for v in spec["volumes"]}
    assert worker["empaia-slides-data"]["persistentVolumeClaim"]["readOnly"]
    assert {e["name"]: e.get("value") for e in spec["containers"][0]["env"]}[
        "EMPAIA_SLIDE_ROOT"
    ] == "/data"


def test_pixelmaps_on_a_claim_without_slides_get_their_own_volume() -> None:
    settings = dict(TWO_SLIDE_CLAIMS)
    settings["empaia.pixelmapDirectWrite"] = {
        "enabled": True,
        "existingClaim": "pixelmaps",
        "subPath": "store",
    }
    pod = render(TEST_VALUES, **settings)[
        ("Deployment", "model-service-control-plane")
    ]["spec"]["template"]["spec"]

    assert {
        "name": "empaia-pixelmaps",
        "persistentVolumeClaim": {"claimName": "pixelmaps"},
    } in pod["volumes"]
    assert {
        "name": "empaia-slides-projects",
        "persistentVolumeClaim": {"claimName": "projects-rw", "readOnly": True},
    } in pod["volumes"]
    assert {
        "name": "empaia-pixelmaps",
        "mountPath": "/mnt/empaia-pixelmaps",
        "subPath": "store",
    } in pod["containers"][0]["volumeMounts"]


@pytest.mark.parametrize(
    ("root", "message"),
    [("", "slideRoot is required"), ("/srv", "does not contain slide volume mount")],
)
def test_several_slide_claims_need_a_root_containing_them(
    root: str, message: str
) -> None:
    settings = dict(TWO_SLIDE_CLAIMS)
    settings["empaia.slideRoot"] = root
    with pytest.raises(subprocess.CalledProcessError) as failed:
        render(TEST_VALUES, **settings)

    assert message in failed.value.stderr


def test_the_proxy_comes_from_values() -> None:
    def proxy_env(objects: dict[tuple[str, str], Any]) -> list[dict[str, str]]:
        spec = objects[("RayService", "model-service")]["spec"]["rayClusterConfig"]
        pods = [spec["headGroupSpec"], *spec["workerGroupSpecs"]]
        return [
            e
            for pod in pods
            for container in pod["template"]["spec"]["containers"]
            for e in container.get("env", [])
            if e["name"].endswith("_PROXY")
        ]

    assert proxy_env(render(TEST_VALUES, proxy={"head": {}, "workers": {}})) == []
    assert {"name": "HTTPS_PROXY", "value": "http://p:1"} in proxy_env(
        render(TEST_VALUES, proxy={"head": {"HTTPS_PROXY": "http://p:1"}})
    )
