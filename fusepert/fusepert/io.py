"""File integrity, prepared-data storage and resource provenance."""

from pathlib import Path
import hashlib
import json
import urllib.request
import tempfile
import os
import anndata as ad


def file_hash(path: str | Path) -> str:
    """Compute the SHA256 digest in bounded-memory chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_files(paths):
    """Raise an error listing every missing input file."""
    missing = [str(path) for path in paths if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError("Missing required files:\n" + "\n".join(missing))


def save_expression(adata, path, split_file):
    """Save prepared AnnData and the checksum of the fixed split used to prepare it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    adata.uns["fusepert_fixed_split"] = {
        "path": str(split_file),
        "sha256": file_hash(split_file),
    }
    with ad.settings.override(allow_write_nullable_strings=True):
        adata.write_h5ad(path, compression="gzip")


def validate_fixed_split(adata, split_file):
    """Check split provenance, accepting older prepared files without recomputation.

    Legacy provenance field names are normalized in memory only after the supplied
    split checksum matches. This does not change cell membership or expression.
    """
    provenance = adata.uns.get(
        "fusepert_fixed_split", adata.uns.get("tutorial_fixed_split", {})
    )
    if provenance.get("sha256") != file_hash(split_file):
        raise ValueError(
            "Fixed split differs from the prepared data; prepare the data and priors again"
        )
    adata.uns["fusepert_fixed_split"] = dict(provenance)
    adata.uns.pop("tutorial_fixed_split", None)
    if (
        "fusepert_resources_json" not in adata.uns
        and "tutorial_resources_json" in adata.uns
    ):
        adata.uns["fusepert_resources_json"] = adata.uns.pop("tutorial_resources_json")


def attach_resource_provenance(adata, assets, root):
    """Record user-specified resource paths, URLs and actual file checksums."""
    adata.uns["fusepert_resources_json"] = json.dumps(
        {
            key: {
                "path": item["path"],
                "source_url": item.get("source_url", ""),
                "download_url": item.get("download_url", ""),
                "sha256": file_hash(Path(root) / item["path"]),
            }
            for key, item in assets.items()
        },
        sort_keys=True,
    )


def download_file(url, destination, *, sha256=None):
    """Download an explicit HTTPS URL; reuse existing files and check a supplied hash.

    The caller chooses both URL and destination. Files are staged beside the
    destination so an interrupted download does not leave a completed-looking file.
    """
    path = Path(destination)
    if path.exists():
        if not path.is_file():
            raise ValueError(f"Download destination is not a file: {path}")
        if sha256 and file_hash(path) != sha256:
            raise ValueError(f"SHA256 mismatch: {path}")
        return path
    if not str(url).startswith("https://"):
        raise ValueError(
            "Provide a direct HTTPS download URL or place the file manually"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".partial", dir=path.parent
    )
    os.close(fd)
    temporary = Path(temporary)
    try:
        urllib.request.urlretrieve(url, temporary)
        if sha256 and file_hash(temporary) != sha256:
            raise ValueError(f"SHA256 mismatch: {path}")
        # A concurrent downloader must not silently replace a completed file.
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


__all__ = [
    "file_hash",
    "require_files",
    "save_expression",
    "validate_fixed_split",
    "attach_resource_provenance",
    "download_file",
]
