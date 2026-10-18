import os
import pickle
from urllib.parse import unquote, urlsplit


SEP = " [SEP] "


def load_uri_triples(triples_path):
    if not os.path.isfile(triples_path):
        raise FileNotFoundError(
            "Held-out triples file not found: {}".format(triples_path)
        )

    raw_triple_count = 0
    triples = set()
    with open(triples_path, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            fields = tuple(
                field.strip()
                for field in line.rstrip("\r\n").split("\t")
            )
            if len(fields) != 3 or any(not field for field in fields):
                raise ValueError(
                    "Invalid held-out triple at {}:{}; expected exactly three "
                    "non-empty tab-separated fields".format(
                        triples_path, line_number
                    )
                )

            raw_triple_count += 1
            triples.add(fields)

    return raw_triple_count, triples


def load_textualized_held_out_triples(test_triples_path, entity_to_text_dict_path):
    if not os.path.isfile(test_triples_path):
        raise FileNotFoundError(
            "Held-out triples file not found: {}".format(test_triples_path)
        )
    if not os.path.isfile(entity_to_text_dict_path):
        raise FileNotFoundError(
            "Entity-to-text mapping file not found: {}".format(
                entity_to_text_dict_path
            )
        )

    try:
        with open(entity_to_text_dict_path, "rb") as f:
            entity_to_text_dict = pickle.load(f)
    except Exception as exc:
        raise ValueError(
            "Failed to load entity-to-text mapping from {}: {}".format(
                entity_to_text_dict_path, exc
            )
        ) from exc

    if not isinstance(entity_to_text_dict, dict):
        raise ValueError(
            "Entity-to-text mapping must be a dict: {}".format(
                entity_to_text_dict_path
            )
        )
    for uri, text in entity_to_text_dict.items():
        if not isinstance(uri, str) or not isinstance(text, str):
            raise ValueError(
                "Entity-to-text mapping must contain only string keys and values: {}".format(
                    entity_to_text_dict_path
                )
            )

    raw_triple_count, uri_triples = load_uri_triples(test_triples_path)
    textualized_triples = {
        tuple(entity_to_text_dict.get(uri, uri) for uri in triple)
        for triple in uri_triples
    }

    return raw_triple_count, textualized_triples


def normalize_entity_identifier(identifier):
    if not isinstance(identifier, str):
        raise TypeError("Entity identifier must be a string")

    value = identifier.strip()
    if not value:
        return value

    parsed = urlsplit(value)
    if parsed.fragment:
        local_name = parsed.fragment
    elif parsed.scheme or parsed.netloc:
        local_name = parsed.path.rstrip("/").rsplit("/", 1)[-1]
    else:
        local_name = value.rsplit("#", 1)[-1].rstrip("/").rsplit("/", 1)[-1]

    return unquote(local_name)


def filter_held_out_description_items(description_items, held_out_entity_uris):
    held_out_identifiers = {
        normalize_entity_identifier(uri)
        for uri in held_out_entity_uris
    }

    return [
        (identifier, description)
        for identifier, description in description_items
        if normalize_entity_identifier(identifier) not in held_out_identifiers
    ]


def _match_held_out_axiom_triples(segments, held_out_by_subject):
    if len(segments) < 5 or segments[1].casefold() not in {
        "subclassof", "equivalentto"
    }:
        return set()

    subject = segments[0]
    held_out_properties = held_out_by_subject.get(subject, {})
    matches = set()
    for index in range(2, len(segments) - 2):
        predicate = segments[index]
        forbidden_targets = held_out_properties.get(predicate)
        if not forbidden_targets:
            continue

        operator = segments[index + 1].casefold()
        if operator not in {"some", "only", "min", "max", "exactly"}:
            continue
        target_start = index + 2
        if operator in {"min", "max", "exactly"}:
            if not segments[target_start].isdigit():
                continue
            target_start += 1

        targets = set(segments[target_start:])
        matches.update(
            (subject, predicate, target)
            for target in forbidden_targets.intersection(targets)
        )
    return matches


def load_structured_corpus(corpus_path, held_out_triples=None):
    samples = []
    removed_count = 0
    matched_triples = set()
    held_out_by_subject = {}
    for subject, predicate, obj in held_out_triples or ():
        held_out_by_subject.setdefault(subject, {}).setdefault(
            predicate, set()
        ).add(obj)

    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in f:
            sentence = line.rstrip("\r\n")
            sentence_matches = set()

            if held_out_triples:
                segments = sentence.split(SEP)
                for index in range(len(segments) - 2):
                    candidate = tuple(segments[index:index + 3])
                    if candidate in held_out_triples:
                        sentence_matches.add(candidate)
                sentence_matches.update(
                    _match_held_out_axiom_triples(
                        segments, held_out_by_subject
                    )
                )

            if sentence_matches:
                removed_count += 1
                matched_triples.update(sentence_matches)
            else:
                samples.append(sentence)

    return samples, removed_count, matched_triples
