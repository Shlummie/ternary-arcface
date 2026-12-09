"""Validate or publish only the reviewed, bounded shlummi model release."""
import argparse
import json
from pathlib import Path

from _bootstrap import ROOT
from prepare_hf_release import REPO_ID, MODEL_SHA256, verify_inventory
from hf_release_privacy import scan_release
from ternary_arcface.utils import save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("--publish", action="store_true", help="Create/upload the public model repository")
    parser.add_argument("--purge-history", action="store_true", help="Remove superseded public revisions after verifying the cleaned upload")
    parser.add_argument("--evidence", type=Path)
    args = parser.parse_args()
    folder = args.release.resolve()
    release = verify_inventory(folder)
    privacy_scan = scan_release(folder)
    if args.purge_history and (not args.publish or "privacy_cleanup" not in release):
        raise ValueError("History cleanup requires a verified privacy release and --publish")
    if release["repo_id"] != REPO_ID:
        raise ValueError("This uploader is scoped to the requested repository")
    files = sorted([*release["files"], "release.json"])
    total = sum((folder / name).stat().st_size for name in files)
    if total > 64 * 1024**2:
        raise ValueError("Upload exceeds 64 MiB")
    from huggingface_hub import HfApi, ModelCard, hf_hub_download, snapshot_download, constants
    if constants.ENDPOINT.rstrip("/") != "https://huggingface.co":
        raise ValueError("Unexpected Hugging Face endpoint")
    api = HfApi(endpoint="https://huggingface.co")
    identity = api.whoami()
    if identity["name"] != "shlummi":
        raise ValueError("The authenticated account does not match the requested shlummi account")
    ModelCard.load(str(folder / "README.md")).validate()
    exists = api.repo_exists(REPO_ID, repo_type="model")
    private = False
    parent_commit = None
    delete_files = []
    previous_commits = []
    if exists:
        info = api.model_info(REPO_ID)
        parent_commit = info.sha
        private = info.private
        names = {s.rfilename for s in info.siblings}
        if names - {".gitattributes"}:
            if "release.json" not in names:
                raise ValueError("Existing repository contains another release; refusing to overwrite")
            previous_path = hf_hub_download(REPO_ID, "release.json", revision=info.sha,
                                            cache_dir=str(ROOT / ".tmp/hf-publish-cache"))
            previous = json.loads(Path(previous_path).read_text())
            previous_source = previous.get("privacy_cleanup", {}).get("source_model_sha256", previous.get("model_sha256"))
            if previous_source != MODEL_SHA256:
                raise ValueError("Existing repository holds a different model; refusing to overwrite")
            delete_files = sorted(names - set(files))
            if set(delete_files) - {"ternary_arcface_inference-0.1.0-py3-none-any.whl",
                                   "ternary_arcface_inference-0.1.1-py3-none-any.whl",
                                   "ternary_arcface_inference-0.2.0-py3-none-any.whl"}:
                raise ValueError("Existing repository contains files outside this release")
        if args.purge_history:
            refs = api.list_repo_refs(REPO_ID, repo_type="model")
            if [branch.name for branch in refs.branches] != ["main"] or refs.tags or refs.converts:
                raise ValueError("History cleanup is limited to the single main branch with no other references")
            previous_commits = [item.commit_id for item in api.list_repo_commits(REPO_ID, repo_type="model")]
    result = {"repo_id": REPO_ID, "url": "https://huggingface.co/" + REPO_ID,
              "authenticated_user": identity["name"], "model_card_validated": True,
              "existing_repository": exists, "release_files": len(files),
              "upload_bytes": total, "model_sha256": release["model_sha256"],
              "privacy_scan": privacy_scan, "superseded_files_removed": delete_files,
              "history_cleanup_requested": args.purge_history}
    if not args.publish:
        result["status"] = "ready_to_publish"
        save_json(args.evidence or ROOT / "results/evidence/hf_publish_preflight.json", result)
        print(json.dumps(result, indent=2))
        return
    api.create_repo(REPO_ID, repo_type="model", private=False, exist_ok=True)
    commit = api.upload_folder(
        repo_id=REPO_ID, repo_type="model", folder_path=str(folder),
        allow_patterns=files,
        delete_patterns=delete_files, parent_commit=parent_commit,
        commit_message=f"Release ternary ArcFace R100 v{release['release_version']} with sanitized metadata and unchanged weights",
    )
    if private:
        api.update_repo_settings(REPO_ID, repo_type="model", private=False)
    # Prove the exact commit is public and all release files survive the Hub round trip.
    snapshot = Path(snapshot_download(REPO_ID, repo_type="model", revision=commit.oid,
                                    allow_patterns=files, token=False, max_workers=4,
                                    cache_dir=str(ROOT / ".tmp/hf-public-download")))
    downloaded = verify_inventory(snapshot)
    if downloaded != release:
        raise ValueError("Downloaded release manifest differs from uploaded manifest")
    public_info = HfApi(endpoint="https://huggingface.co", token=False).model_info(REPO_ID, revision=commit.oid)
    if public_info.private:
        raise ValueError("The released repository is not public")
    result.update({"status": "clean_upload_download_verified", "hub_commit": commit.oid,
                   "public": True, "downloaded_snapshot": str(snapshot),
                   "all_file_hashes_verified": True})
    evidence = args.evidence or ROOT / "results/evidence/hf_publication.json"
    save_json(evidence, result)
    final_commit = commit.oid
    if args.purge_history:
        if api.model_info(REPO_ID).sha != commit.oid:
            raise ValueError("Repository changed after upload; refusing to squash unexpected work")
        # Original research artifacts and the prior public snapshot remain local.
        # Invoke --purge-history only with explicit approval to permanently remove public history.
        api.super_squash_history(REPO_ID, branch="main", repo_type="model",
                                 commit_message="ArcFace R100 v0.1.1: sanitized release, identical model weights")
        commits = api.list_repo_commits(REPO_ID, repo_type="model", token=False)
        if len(commits) != 1:
            raise ValueError("Public history cleanup did not leave one clean root commit")
        final_commit = commits[0].commit_id
        snapshot = Path(snapshot_download(REPO_ID, repo_type="model", revision=final_commit,
                                         allow_patterns=files, token=False, max_workers=4,
                                         cache_dir=str(ROOT / ".tmp/hf-public-download")))
        if verify_inventory(snapshot) != release:
            raise ValueError("Squashed public release differs from verified clean upload")
        result.update({"history_squashed": True, "public_commit_count": 1,
                       "superseded_hub_commits": previous_commits,
                       "clean_upload_commit_before_squash": commit.oid})
    result.update({"status": "published_and_download_verified", "hub_commit": final_commit,
                   "public": True, "downloaded_snapshot": str(snapshot),
                   "all_file_hashes_verified": True})
    save_json(evidence, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
