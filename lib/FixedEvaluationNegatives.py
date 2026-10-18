import hashlib
import json
import os
import tempfile

from lib.Helper import Helper


def _file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _entities_sha256(allowed_entities):
    entities = sorted(allowed_entities)
    encoded = json.dumps(entities, ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(encoded.encode('utf-8')).hexdigest()


def load_or_create_fixed_eval_negatives(
    triples, allowed_entities, selected_tasks, seed, split,
    result_dir, ontology_path, negative_ratio=1,
):
    if split not in ('valid', 'test'):
        raise ValueError('Fixed evaluation negatives require valid or test split')
    if negative_ratio < 1:
        raise ValueError('negative_ratio must be positive')

    selected_tasks = [int(task) for task in selected_tasks]
    positives = []
    for triple in triples:
        try:
            if Helper.judge_triple_type(triple) in selected_tasks:
                positives.append(list(triple))
        except ValueError:
            continue

    seed = int(seed)
    cache_dir = os.path.join(result_dir, 'fixed_evaluation_negatives')
    task_suffix = '-'.join(str(task) for task in sorted(selected_tasks))
    cache_path = os.path.join(
        cache_dir, '{}_seed{}_tasks{}.json'.format(split, seed, task_suffix)
    )
    expected = {
        'format_version': 1,
        'split': split,
        'seed': seed,
        'negative_ratio': int(negative_ratio),
        'selected_tasks': selected_tasks,
        'entities_sha256': _entities_sha256(allowed_entities),
        'ontology_sha256': _file_sha256(ontology_path),
        'positives': positives,
    }

    if os.path.isfile(cache_path):
        with open(cache_path, 'r', encoding='utf-8') as source:
            cached = json.load(source)
        for field, value in expected.items():
            if cached.get(field) != value:
                raise ValueError(
                    'Fixed evaluation cache is stale ({}): {}'.format(
                        field, cache_path
                    )
                )
        negatives = cached.get('negatives')
        if not isinstance(negatives, list) or len(negatives) != len(positives):
            raise ValueError('Invalid fixed evaluation cache: {}'.format(cache_path))
        for positive, group in zip(positives, negatives):
            if not isinstance(group, list) or len(group) != negative_ratio:
                raise ValueError('Invalid negative count in {}'.format(cache_path))
            for negative in group:
                if (
                    not isinstance(negative, list)
                    or len(negative) != 3
                    or negative[1] != positive[1]
                    or sum(a != b for a, b in zip(positive, negative)) != 1
                    or any(entity not in allowed_entities for entity in (negative[0], negative[2]))
                    or Helper.is_logically_entailed(negative)
                ):
                    raise ValueError('Invalid fixed negative in {}'.format(cache_path))
        return positives, negatives

    negatives = [
        [
            Helper.get_negative_sample(
                triple, allowed_entities=allowed_entities, seed=seed
            )
            for _ in range(negative_ratio)
        ]
        for triple in positives
    ]
    payload = dict(expected, negatives=negatives)
    os.makedirs(cache_dir, exist_ok=True)
    descriptor, temp_path = tempfile.mkstemp(
        prefix='.fixed_eval_', suffix='.json', dir=cache_dir
    )
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8') as target:
            json.dump(payload, target, ensure_ascii=False, separators=(',', ':'))
        os.replace(temp_path, cache_path)
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)
    return positives, negatives
