"""Compatibilité des protocoles V2 après le déplacement des dépendances.

Les protocoles et résultats historiques ne sont pas réécrits. Les empreintes
identifient deux révisions précises du script : avant et après réorganisation.
Toutes les autres différences (données, code modèle/train/pertes, graine,
hyperparamètres, PyTorch...) restent bloquantes.
"""

import hashlib
from pathlib import Path

HISTORICAL_SCRIPT_SHA256 = "056f9f63b4a3f8f3bf4b486921ac3c422074dee27b3574d4f7332a15a5cfff80"
RELOCATED_SCRIPT_SHA256 = "aed3d99b0438fc9813332ce337f03afd7543a50ea38bf90c3ce18029bc23913a"


def source_sha256(path):
    """Empreinte d'un fichier source Python, avec fins de ligne LF (Git/Windows)."""
    data = Path(path).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def protocols_compatible(recorded, current):
    """Égalité stricte, sauf la paire d'empreintes explicitement auditée."""
    if recorded == current:
        return True
    if not isinstance(recorded, dict) or not isinstance(current, dict):
        return False
    a, b = dict(recorded), dict(current)
    old = a.pop("script_sha256", None)
    new = b.pop("script_sha256", None)
    return (
        {old, new} == {HISTORICAL_SCRIPT_SHA256, RELOCATED_SCRIPT_SHA256}
        and a == b
    )


if __name__ == "__main__":
    import json
    here = Path(__file__).resolve().parent
    actual = source_sha256(here / "train_experiments_v2.py")
    assert actual == RELOCATED_SCRIPT_SHA256, "Script réorganisé différent"
    for folder in ("runs", "runs_kaggle"):
        recorded = json.loads((here / folder / "protocol.json").read_text(encoding="utf-8"))
        assert recorded["script_sha256"] == HISTORICAL_SCRIPT_SHA256
        files = {
            "model": here / "unet_dependencies/model.py",
            "train": here / "unet_dependencies/train.py",
            "losses": here.parent / "losses.py",
        }
        assert {name: source_sha256(path) for name, path in files.items()} == recorded["code_sha256"]
        current = dict(recorded, script_sha256=actual)
        assert protocols_compatible(recorded, current)
        assert protocols_compatible(current, recorded)
        assert not protocols_compatible(recorded, dict(current, seed=43))
        assert not protocols_compatible(recorded, dict(current, script_sha256="0" * 64))
        assert not protocols_compatible(recorded, dict(current, code_sha256={}))
        print(folder, ": empreintes historiques et nouvelle arborescence vérifiées")
    print("Vérification sans entraînement : OK")
