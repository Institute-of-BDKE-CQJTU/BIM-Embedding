#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import re
import os
import sys
import random
from collections import defaultdict, deque
from owlready2 import *
from tqdm import tqdm

sys.path.append(os.path.join(os.path.dirname(__file__), 'lib'))

RDFS_SUBCLASS_OF = "http://www.w3.org/2000/01/rdf-schema#subClassOf"

def URI_parse(uri):
    if '#' in uri:
        namespace, name = uri.rsplit('#', 1)
        if not name:
            name = namespace.rstrip('/').rsplit('/', 1)[-1]
    else:
        name = uri.rstrip('/').rsplit('/', 1)[-1]

    name = name.replace('_', ' ').replace('-', ' ').replace('.', ' ').replace('/', ' '). \
        replace('"', ' ').replace("'", ' ')
    words = []
    for item in name.split():
        matches = re.finditer('.+?(?:(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])|$)', item)
        for m in matches:
            word = m.group(0)
            words.append(word.lower())
    return words

def label_item(item, uri_labels_dict):
    if item in uri_labels_dict:
        value = uri_labels_dict[item]
        if isinstance(value, str):
            return [value]
        elif isinstance(value, list):
            return value
        else:
            return [str(value)]
    elif item.startswith('http://www.w3.org'):
        return [item.split('#')[1].lower()]
    elif item.startswith('http://') or item.startswith('https://'):
        return URI_parse(uri=item)
    else:
        return [item.lower()]

def load_ontology(xml_file_path):
    onto = get_ontology(f"file://{xml_file_path}").load()
    return onto

def extract_subclass_relations(xml_file_path):
    subclass_relations = []
    onto = load_ontology(xml_file_path)
    if not onto:
        return subclass_relations

    for cls in onto.classes():
        for parent in cls.is_a:
            if isinstance(parent, type) and issubclass(parent, Thing):
                subclass_relations.append((cls.iri, parent.iri))

    return subclass_relations

def extract_training_subclass_relations(training_triples_path):
    if not os.path.isfile(training_triples_path):
        raise FileNotFoundError(
            f"Training triples file not found: {training_triples_path}"
        )

    subclass_relations = set()
    raw_triple_count = 0
    with open(training_triples_path, 'r', encoding='utf-8') as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue

            fields = tuple(
                field.strip() for field in line.rstrip('\r\n').split('\t')
            )
            if len(fields) != 3 or any(not field for field in fields):
                raise ValueError(
                    f"Invalid training triple at {training_triples_path}:"
                    f"{line_number}; expected exactly three non-empty "
                    "tab-separated fields"
                )

            raw_triple_count += 1
            subject, predicate, object_ = fields
            if predicate == RDFS_SUBCLASS_OF:
                subclass_relations.add((subject, object_))

    if raw_triple_count == 0:
        raise ValueError(f"Training triples file is empty: {training_triples_path}")
    if not subclass_relations:
        raise ValueError(
            "No rdfs:subClassOf relations were found in the training split: "
            f"{training_triples_path}"
        )

    print(
        "Loaded {} direct rdfs:subClassOf relations exclusively from {} "
        "training triples".format(len(subclass_relations), raw_triple_count)
    )
    return sorted(subclass_relations)

def extract_held_out_subclass_relations(held_out_triples_paths):
    subclass_relations = set()

    for triples_path in held_out_triples_paths or []:
        if not os.path.isfile(triples_path):
            raise FileNotFoundError(
                f"Held-out triples file not found: {triples_path}"
            )

        with open(triples_path, 'r', encoding='utf-8') as f:
            for line_number, line in enumerate(f, start=1):
                if not line.strip():
                    continue

                fields = tuple(
                    field.strip() for field in line.rstrip('\r\n').split('\t')
                )
                if len(fields) != 3 or any(not field for field in fields):
                    raise ValueError(
                        f"Invalid held-out triple at {triples_path}:"
                        f"{line_number}; expected exactly three non-empty "
                        "tab-separated fields"
                    )

                subject, predicate, object_ = fields
                if predicate == RDFS_SUBCLASS_OF:
                    subclass_relations.add((subject, object_))

    return subclass_relations

def build_transitive_closure(relations):
    graph = defaultdict(set)
    all_nodes = set()

    for subclass, superclass in relations:
        graph[subclass].add(superclass)
        all_nodes.add(subclass)
        all_nodes.add(superclass)

    closure = defaultdict(set)

    def get_all_ancestors(node, visited=None):
        if visited is None:
            visited = set()
        if node in visited:
            return set()
        visited.add(node)
        ancestors = set()
        for parent in graph[node]:
            ancestors.add(parent)
            ancestors.update(get_all_ancestors(parent, visited.copy()))
        return ancestors

    for node in all_nodes:
        closure[node] = get_all_ancestors(node)

    return closure

def find_shortest_path(start, end, relations):
    graph = defaultdict(list)
    for subclass, superclass in relations:
        graph[subclass].append(superclass)

    queue = deque([(start, [start])])
    visited = set()

    while queue:
        node, path = queue.popleft()
        if node == end:
            return path
        if node in visited:
            continue
        visited.add(node)
        for neighbor in graph[node]:
            if neighbor not in visited:
                queue.append((neighbor, path + [neighbor]))
    return None

def extract_hierarchical_chains(relations):
    closure = build_transitive_closure(relations)
    chains = []

    for subclass in tqdm(closure, desc="Class hierarchical relation completion", unit="node"):
        for superclass in closure[subclass]:
            is_direct = any(s == subclass and o == superclass for s, o in relations)
            if is_direct:
                continue

            path = find_shortest_path(subclass, superclass, relations)
            if path and len(path) >= 3:
                chains.append(path)

    return chains

def generate_text_chain(path, i, j, uri_labels_dict):
    generated_chains = []
    start_node = path[i]
    end_node = path[j]

    start_text = ' '.join(label_item(start_node, uri_labels_dict))
    end_text = ' '.join(label_item(end_node, uri_labels_dict))

    skip_chain = f"{start_text} [SEP] subclassof [SEP] {end_text}"
    generated_chains.append(skip_chain)

    if j - i > 2:
        skip_path_parts = [start_text, "[SEP]", "subclassof", "[SEP]"]
        for mid_idx in range(i + 2, j, 2):
            if mid_idx < j:
                mid_text = ' '.join(label_item(path[mid_idx], uri_labels_dict))
                skip_path_parts.extend([mid_text, "[SEP]", "subclassof", "[SEP]"])
        skip_path_parts.append(end_text)
        generated_chains.append(' '.join(skip_path_parts))

    return generated_chains

def execute_algorithm(
        xml_file_path,
        entity_to_text_dict,
        target_quantity_k,
        training_triples_path=None,
        held_out_triples_paths=None):
    if training_triples_path is not None:
        R_sub = extract_training_subclass_relations(training_triples_path)
    else:
        R_sub = extract_subclass_relations(xml_file_path)
    held_out_relations = extract_held_out_subclass_relations(
        held_out_triples_paths
    )

    if not R_sub:
        return []

    T = set()

    H = extract_hierarchical_chains(R_sub)

    for path in tqdm(H, desc="Generating skip chains", unit="chain"):
        n = len(path)
        for i in range(n - 2):
            for j in range(i + 2, n):
                if (path[i], path[j]) in held_out_relations:
                    continue
                text_chains = generate_text_chain(path, i, j, entity_to_text_dict)
                for chain in text_chains:
                    T.add(chain)

    T_unique = list(T)

    if len(T_unique) > target_quantity_k:
        random.seed(42)
        T_final = random.sample(T_unique, target_quantity_k)
    else:
        T_final = T_unique

    return T_final

def generate_and_append_skip_chains(
        xml_file_path,
        output_file_path,
        entity_to_text_dict,
        count=1000,
        training_triples_path=None,
        held_out_triples_paths=None):
    T_final = execute_algorithm(
        xml_file_path,
        entity_to_text_dict,
        count,
        training_triples_path=training_triples_path,
        held_out_triples_paths=held_out_triples_paths
    )

    if not T_final:
        return 0

    os.makedirs(os.path.dirname(output_file_path), exist_ok=True)
    with open(output_file_path, 'a', encoding='utf-8') as f:
        for chain in sorted(T_final):
            f.write(chain + '\n')

    return len(T_final)

def main(count=1000):
    xml_file_path = "./data/ifcOWL.xml"
    output_file_path = "./result/ifcOWL/subgraphs/skip_subclass_chains.txt"

    entity_to_text_dict = {}
    T_final = execute_algorithm(xml_file_path, entity_to_text_dict, count)

    if not T_final:
        return

    os.makedirs(os.path.dirname(output_file_path), exist_ok=True)
    with open(output_file_path, 'w', encoding='utf-8') as f:
        for chain in sorted(T_final):
            f.write(chain + '\n')
