"""Mini validateur OpenAPI (sans dépendance) : vérifie qu'une réponse respecte un schéma du fichier docs/openapi.yaml."""
from pathlib import Path

import yaml

SPEC_PATH = Path(__file__).resolve().parent.parent / "docs" / "openapi.yaml"


def load_spec():
    return yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))


def resolve(spec, node):
    while isinstance(node, dict) and "$ref" in node:
        target = spec
        for part in node["$ref"].lstrip("#/").split("/"):
            target = target[part]
        node = target
    return node


def check(spec, schema, value, path="$"):
    """Retourne la liste des écarts entre `value` et `schema` (vide = conforme)."""
    schema = resolve(spec, schema)
    errors = []
    if value is None:
        return [] if schema.get("nullable") else ["%s : valeur nulle non permise" % path]
    if "oneOf" in schema:
        if not any(not check(spec, option, value, path) for option in schema["oneOf"]):
            errors.append("%s : ne correspond à aucune option" % path)
        return errors
    kind = schema.get("type")
    if kind == "string":
        if not isinstance(value, str):
            return ["%s : chaîne attendue" % path]
        if "enum" in schema and value not in schema["enum"]:
            errors.append("%s : %r hors énumération %s" % (path, value, schema["enum"]))
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            errors.append("%s : trop long" % path)
        if "minLength" in schema and len(value) < schema["minLength"]:
            errors.append("%s : trop court" % path)
    elif kind == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            return ["%s : entier attendu" % path]
    elif kind == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return ["%s : nombre attendu" % path]
    elif kind == "boolean":
        if not isinstance(value, bool):
            return ["%s : booléen attendu" % path]
    elif kind == "array":
        if not isinstance(value, list):
            return ["%s : liste attendue" % path]
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append("%s : trop d'éléments" % path)
        for i, item in enumerate(value):
            errors += check(spec, schema.get("items", {}), item, "%s[%d]" % (path, i))
    elif kind == "object":
        if not isinstance(value, dict):
            return ["%s : objet attendu" % path]
        for name in schema.get("required", []):
            if name not in value:
                errors.append("%s : champ obligatoire absent : %s" % (path, name))
        for name, sub in schema.get("properties", {}).items():
            if name in value:
                errors += check(spec, sub, value[name], "%s.%s" % (path, name))
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append("%s : sous le minimum" % path)
        if "maximum" in schema and value > schema["maximum"]:
            errors.append("%s : au-dessus du maximum" % path)
    return errors


def response_schema(spec, path, method, status):
    op = spec["paths"][path][method]
    return op["responses"][str(status)]["content"]["application/json"]["schema"]


def check_response(path, method, status, body):
    spec = load_spec()
    return check(spec, response_schema(spec, path, method, status), body)