"""Create the first CVAT task and verify that the original boxes are loaded."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time

import requests


TASK_NAME = "PillBox4 라벨 검수 · 14장"
REVIEW_TAGS = ("검수 완료", "보류")
SOURCE_ID = "source_annotation_id"


def connect(args):
    session = requests.Session()
    session.trust_env = False
    session.headers.update({"Host": args.host})

    def call(method, route, **kwargs):
        response = session.request(method, args.url + "/api" + route, timeout=120, **kwargs)
        if not response.ok:
            raise RuntimeError("{} {}: {} {}".format(method, route, response.status_code, response.text[:700]))
        return response.json() if response.content else None

    session.headers["Authorization"] = "Token " + args.token_file.read_text().strip()
    return call


def upload_images(call, task, work, records):
    with ExitStack() as stack:
        uploads = [
            (
                "client_files[{}]".format(index),
                (item["upload_name"], stack.enter_context((work / item["upload_name"]).open("rb")), "image/png"),
            )
            for index, item in enumerate(records)
        ]
        request = call(
            "POST",
            "/tasks/{}/data".format(task),
            data={"image_quality": 100, "sorting_method": "lexicographical", "use_cache": "true"},
            files=uploads,
        )
    request_id = request["rq_id"]
    for _ in range(90):
        result = call("GET", "/requests/" + request_id)
        status = result["status"]
        if status == "finished":
            return
        if status in ("failed", "canceled"):
            raise RuntimeError("Image import {}: {}".format(status, result.get("message", "")))
        time.sleep(2)
    raise RuntimeError("Timed out waiting for CVAT image import")


def annotations_for(records, frames, labels):
    by_name = {frame["name"]: (index, frame) for index, frame in enumerate(frames)}
    if set(by_name) != {item["upload_name"] for item in records}:
        raise ValueError("The CVAT frame list does not match the 14 review images")
    shapes = []
    for record in records:
        index, frame = by_name[record["upload_name"]]
        if (frame["width"], frame["height"]) != (record["width"], record["height"]):
            raise ValueError("Unexpected CVAT dimensions for {}".format(record["upload_name"]))
        for box in record["boxes"]:
            x, y, width, height = box["bbox"]
            label = labels[box["category_id"]]
            attr_id = next(attr["id"] for attr in label["attributes"] if attr["name"] == SOURCE_ID)
            shapes.append(
                {
                    "type": "rectangle",
                    "frame": index,
                    "label_id": label["id"],
                    "points": [x, y, x + width, y + height],
                    "attributes": [{"spec_id": attr_id, "value": str(box["id"])}],
                }
            )
    return shapes


def shape_key(shape):
    return (shape["frame"], shape["label_id"], tuple(shape["points"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18874")
    parser.add_argument("--host", default="sykim.tail671b6e.ts.net")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--token-file", type=Path, required=True)
    args = parser.parse_args()
    data_dir = args.work / "import"
    manifest = json.loads((data_dir / "manifest.json").read_text())
    records = manifest["images"]
    editor = connect(args)
    owner_id = editor("GET", "/users/self")["id"]
    task_candidates = [
        item for item in editor("GET", "/tasks", params={"name": TASK_NAME})["results"]
        if item["name"] == TASK_NAME
    ]
    if len(task_candidates) > 1:
        raise RuntimeError("Multiple identical task names")
    if task_candidates:
        task = task_candidates[0]
        if task["owner"]["id"] != owner_id:
            raise RuntimeError("Existing review task has another owner")
    else:
        annotation = {"name": SOURCE_ID, "input_type": "text", "mutable": False, "default_value": "", "values": [""]}
        labels = [
            {"name": "{} | {}".format(key, name), "type": "rectangle", "attributes": [annotation]}
            for key, name in sorted(manifest["categories"].items(), key=lambda item: int(item[0]))
        ]
        labels.extend({"name": name, "type": "tag"} for name in REVIEW_TAGS)
        task = editor("POST", "/tasks", json={
            "name": TASK_NAME,
            "labels": labels,
        })
    task_id = task["id"]
    if not editor("GET", "/jobs", params={"task_id": task_id})["results"]:
        upload_images(editor, task_id, data_dir, records)
    frames = editor("GET", "/tasks/{}/data/meta".format(task_id))["frames"]
    all_labels = editor("GET", "/labels", params={"task_id": task_id, "page_size": 100})["results"]
    tags = {label["name"] for label in all_labels if label["type"] == "tag"}
    if tags != set(REVIEW_TAGS):
        raise RuntimeError("Missing per-image review tags")
    labels_by_category = {
        int(label["name"].split(" | ", 1)[0]): label
        for label in all_labels if label["type"] == "rectangle"
    }
    if set(labels_by_category) != {int(key) for key in manifest["categories"]}:
        raise RuntimeError("The CVAT task does not contain the full category mapping")
    expected = annotations_for(records, frames, labels_by_category)
    route = "/tasks/{}/annotations".format(task_id)
    current = editor("GET", route)
    if not any(current.get(kind) for kind in ("shapes", "tags", "tracks", "intervals")):
        editor("PUT", route, json={"version": current["version"], "shapes": expected, "tags": [], "tracks": []})
    stored = editor("GET", route)
    if sorted(map(shape_key, stored["shapes"])) != sorted(map(shape_key, expected)) or stored["tags"]:
        raise RuntimeError("Existing review edits detected or initial upload mismatch. The task was preserved.")
    if any(len(shape["attributes"]) != 1 or not shape["attributes"][0]["value"] for shape in stored["shapes"]):
        raise RuntimeError("Original COCO IDs were not preserved")
    jobs = editor("GET", "/jobs", params={"task_id": task_id})["results"]
    if len(jobs) != 1:
        raise RuntimeError("Expected one review job")
    job = jobs[0]["id"]
    details = {
        "task_id": task_id,
        "job_id": job,
        "frames": len(frames),
        "rectangles": len(stored["shapes"]),
        "categories": len(labels_by_category),
        "job_path": "/tasks/{}/jobs/{}".format(task_id, job),
    }
    (args.work / "task.json").write_text(json.dumps(details, indent=2) + "\n")
    print(json.dumps(details))


if __name__ == "__main__":
    main()
