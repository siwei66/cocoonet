"""Persistence of prepared model artifacts in managed storage."""

from pathlib import Path

from cocoonet._contracts.execution import ModelFamily
from cocoonet._storage.publication import StorageError, publish_staged_file, staged_file_path


def serialize_managed_model(
    model: object,
    family: ModelFamily | None,
    final_path: Path,
    /,
) -> None:
    """Serialize and atomically publish one prepared model artifact.

    Parameters
    ----------
    model
        Prepared trusted model or validated UTF-8 JSON bytes for a declarative
        specification.
    family
        Construction family of a trusted model. Use ``None`` for a prepared
        declarative specification.
    final_path
        Destination returned by the corresponding root model path builder.
        The caller owns the transfer directory and coordinates publication.

    Raises
    ------
    TypeError
        If a declarative specification is not supplied as bytes.
    ValueError
        If the family is unsupported, the extension conflicts with the selected
        format, or the immutable destination already exists.
    StorageError
        If the staging file cannot be written or published.

    Notes
    -----
    The caller validates and prepares the input before serialization. Trusted
    serialization can invoke user code. The caller must supply a live trusted
    object or a model prepared inside the execution boundary.

    Node usage scope: Root - Publishes prepared model artifacts for transfer.
    """
    if family is ModelFamily.SKLEARN:
        extension = ".joblib"
    elif family is ModelFamily.SKLEARN_LIKE:
        extension = ".dill"
    elif family is None:
        extension = ".json"
        if not isinstance(model, bytes):
            raise TypeError("A declarative model specification must be bytes.")
    else:
        raise ValueError(f"Unsupported managed model family: {family!r}.")

    if final_path.suffix != extension:
        raise ValueError(f"Managed model path must end in {extension!r}.")

    staging = staged_file_path(final_path)
    try:
        final_path.parent.mkdir(parents=True, exist_ok=True)
        stream = staging.open("xb")
    except OSError as error:
        raise StorageError(f"Cannot create managed model staging file {str(staging)!r}.") from error

    # Only the writer that created the staging file owns its cleanup.
    try:
        with stream:
            if isinstance(model, bytes) and family is None:
                stream.write(model)
            elif family is ModelFamily.SKLEARN:
                import joblib

                joblib.dump(model, stream)
            else:
                import dill

                dill.dump(model, stream)

        publish_staged_file(final_path)
    except BaseException:
        staging.unlink(missing_ok=True)
        raise


def load_managed_model(final_path: Path, /) -> bytes:
    """Read one managed model artifact as opaque bytes.

    Parameters
    ----------
    final_path
        Published artifact path returned by a root or worker model path
        builder. Supported managed formats are ``.joblib``, ``.dill``, and
        ``.json``.

    Returns
    -------
    bytes
        Exact file contents owned by the caller.

    Raises
    ------
    ValueError
        If the path has an unsupported managed model extension.
    OSError
        If the artifact cannot be opened or read.

    Notes
    -----
    The caller selects the trusted or declarative path builder and checks
    containment before reading. This function reads the entire file into
    memory. Executable deserialization belongs inside the execution boundary.

    Node usage scope: Shared - Reads published model bytes for transfer or isolated execution.
    """
    if final_path.suffix not in (".joblib", ".dill", ".json"):
        raise ValueError(f"Unsupported managed model extension: {final_path.suffix!r}.")

    return final_path.read_bytes()


def load_user_model_input(model_path: Path, family: ModelFamily, /) -> tuple[str, bytes]:
    """Read a registered Phase 6 model file and preserve its suffixes.

    Parameters
    ----------
    model_path
        Canonical file path retained by the root model registry.
    family
        Construction family selected at registration.

    Returns
    -------
    tuple[str, bytes]
        Complete suffix chain, including leading dots, and the exact file
        contents owned by the caller.

    Raises
    ------
    ValueError
        If the family is unsupported or the final extension is incompatible
        with the registered family.
    OSError
        If the file cannot be opened or read.

    Notes
    -----
    The caller routes executable bytes to the isolated execution boundary
    and declarative bytes to the JSON specification validator. Live model
    objects bypass this file reader.

    Node usage scope: Root - Reads registered model files before input preparation.
    """
    if family is ModelFamily.SKLEARN:
        extensions: tuple[str, ...] = (".joblib", ".json")
    elif family is ModelFamily.SKLEARN_LIKE:
        extensions = (".joblib", ".pkl", ".dill")
    else:
        raise ValueError(f"Unsupported Phase 6 model family: {family!r}.")

    # Select the format by its final extension while retaining earlier suffixes for preparation.
    if model_path.suffix not in extensions:
        raise ValueError(f"Unsupported model input extension {model_path.suffix!r} for {family.value!r}.")

    return "".join(model_path.suffixes), model_path.read_bytes()
