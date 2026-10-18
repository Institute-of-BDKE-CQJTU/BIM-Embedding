import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTHONHASHSEED", "0")

import sys
import json
import torch
import rdflib
import pickle
import random
import argparse
import subprocess
import numpy as np
import re
from lib.Helper import Helper
from lib.FixedEvaluationNegatives import load_or_create_fixed_eval_negatives
from lib.models.MTL import MTL
from lib.Subgraph import Subgraph
from ordered_set import OrderedSet
from collections import defaultdict
from lib.Projection import Projection
from rdflib.namespace import RDF, RDFS
from torch.utils.data import DataLoader
from lib.Random_Walk import Random_Walk
from lib.MLM_Dataset import LengthBucketBatchSampler, MLMDataset
from lib.models.PretrainBertForMLM import PretrainBertForMLM
from lib.Label import URI_parse, pre_process_words, label_item, label_item_simple
from lib.MTL_Datasets import MTL_Train_Dataset, MTL_Evaluate_Dataset, MTL_Valid_Dataset
from lib.SubclassSkipChainGenerator import generate_and_append_skip_chains
from lib.HeldOutTripleFilter import (
    load_uri_triples,
    load_structured_corpus,
    filter_held_out_description_items,
    load_textualized_held_out_triples,
)
from transformers import AutoTokenizer, BertConfig, DataCollatorForLanguageModeling, BertForMaskedLM


def set_seed(seed):
    """Make the pipeline reproducible.

    Seeds every random source used by the multi-task stage (python ``random``,
    NumPy, PyTorch CPU and every CUDA device) and pins the cuDNN/cuBLAS backends
    to their deterministic kernels. Together with the seeded DataLoader
    generators and the per-item negative-sampling RNG this makes two runs of the
    same configuration produce identical results.
    """
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    Helper.set_rng_seed(seed)


def make_worker_init_fn(base_seed):
    """Give every DataLoader worker an independent-but-deterministic RNG stream."""
    def _worker_init_fn(worker_id):
        worker_seed = int(base_seed) + worker_id
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)
        Helper.set_rng_seed(base_seed)
    return _worker_init_fn

def remove_json_comments(json_string):
    json_string = re.sub(r'/\*.*?\*/', '', json_string, flags=re.DOTALL)
    lines = json_string.split('\n')
    cleaned_lines = []

    for line in lines:
        in_string = False
        escape_next = False
        comment_start = -1

        for i, char in enumerate(line):
            if escape_next:
                escape_next = False
                continue

            if char == '\\' and in_string:
                escape_next = True
                continue

            if char == '"' and not escape_next:
                in_string = not in_string
                continue

            if not in_string and char == '/' and i + 1 < len(line) and line[i + 1] == '/':
                comment_start = i
                break

        if comment_start >= 0:
            cleaned_lines.append(line[:comment_start].rstrip())
        else:
            cleaned_lines.append(line)

    return '\n'.join(cleaned_lines)

def load_json_with_comments(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    cleaned_content = remove_json_comments(content)

    return json.loads(cleaned_content)

PIPELINE_STEPS = ("multi_views", "fine_tune", "multi_task")

parser = argparse.ArgumentParser()
parser.add_argument(
    "--step-option",
    choices=PIPELINE_STEPS + ("all",),
    help="Override config step_option; use 'all' to run the full pipeline.",
)
cli_args = parser.parse_args()
try:
    loaded_args = load_json_with_comments('./configs/config.json')
    args = argparse.Namespace(**loaded_args)
except FileNotFoundError:
    parser.error("Config file not found: ./configs/config.json")
except json.JSONDecodeError as e:
    parser.error("Invalid JSON config: {}".format(e))

if cli_args.step_option is not None:
    args.step_option = cli_args.step_option

repro_seed = int(getattr(args, 'seed', 42))
set_seed(repro_seed)
print("Reproducibility seed: {}".format(repro_seed), flush=True)

ontology_file_name_suffix = ".nt" if args.ontology_name in ["foodon", "go"] else ".xml"
ontology_name = args.ontology_name
ontology_file_path = args.ontology_file_path
related_file_save_path = args.related_file_save_path
lm_file_path = args.lm_file_path
step_option = args.step_option

if step_option == "all":
    project_root = os.path.dirname(os.path.abspath(__file__))
    script_path = os.path.join(project_root, "bim_embedding.py")
    for index, pipeline_step in enumerate(PIPELINE_STEPS, start=1):
        print(
            "Pipeline stage {}/{}: {}".format(
                index, len(PIPELINE_STEPS), pipeline_step
            ),
            flush=True,
        )
        result = subprocess.run(
            [sys.executable, script_path, "--step-option", pipeline_step],
            cwd=project_root,
        )
        if result.returncode != 0:
            raise SystemExit(result.returncode)
    raise SystemExit(0)

device = "cuda:1" if torch.cuda.is_available() else "cpu"

projection = Projection(ontology_file_path=ontology_file_path, ontology_name=ontology_name)

if step_option == "multi_views":
    os.makedirs(related_file_save_path, exist_ok=True)
    os.makedirs(os.path.join(related_file_save_path, 'subgraphs'), exist_ok=True)

    projection.extract_and_projection()
    projection.save_rdf_graph_to_file(rdf_file_dir=related_file_save_path, ontology_name=ontology_name)

    projection.extract_uris()
    obj_properties = projection.get_obj_props()
    data_properties = projection.get_data_props()
    anno_properties = projection.get_anno_props()
    classes = projection.get_classes()
    individuals = projection.get_individuals()

    with open(related_file_save_path+"entities_props_dict.pkl", 'wb') as f:
        entities_props_dict = {"classes": classes, "individuals": individuals, "obj_props": obj_properties, "data_props": data_properties}
        pickle.dump(entities_props_dict, f)

    entities_and_props = classes.union(individuals).union(obj_properties).union(anno_properties).union(data_properties).union((str(RDF.type), str(RDFS.subClassOf)))

    subgraph = Subgraph(related_file_save_path + args.ontology_name + ontology_file_name_suffix)
    subgraph.generate_subgraphs(classes, individuals, obj_properties, data_properties, related_file_save_path+'subgraphs/')
    Helper.build_mtl_training_datasets(args)

    with open(related_file_save_path+"entities_props.txt", 'w') as f:
        for e in entities_and_props:
            f.write('%s\n' % e)

    projection.create_manchester_syntax_axiom()
    with open(related_file_save_path+"axioms.txt", 'w') as f:
        for ax in projection.axioms_manchester:
            f.write('%s\n' % ax)

    uri_labels_dict = dict()
    annotations_list = list()
    projection.get_annotations()
    for eop in entities_and_props:
        if eop in projection.entity_to_labels_dict and len(projection.entity_to_labels_dict[eop]) > 0:
            labels_list = sorted(
                projection.entity_to_labels_dict[eop]
            )[0]
            uri_labels_dict[eop] = pre_process_words(words=labels_list.split())

    for eop in entities_and_props:
        if eop in projection.entity_to_all_annotations_dict:
            for value in projection.entity_to_all_annotations_dict[eop]:
                if (value is not None) and (not (eop in projection.entity_to_labels_dict and value in projection.entity_to_labels_dict[eop])):
                    annotation = [eop] + value.split()
                    annotations_list.append(annotation)

    with open(related_file_save_path+"annotations.txt", 'w') as f:
        for e in projection.entity_to_labels_dict:
            for v in projection.entity_to_labels_dict[e]:
                f.write('%s label %s\n' % (e, v))
        for a in annotations_list:
            f.write('%s\n' % ' '.join(a))

    uri_sentences = list()
    rw_sentences = list()
    axiom_sentences = list()

    rdf_file_path = related_file_save_path+ontology_name+'.xml'
    random_walk = Random_Walk(rdf_file_path=rdf_file_path, walk_depth=4, classes=classes.union(individuals))
    walks = random_walk.get_walks()
    rw_sentences += [list(map(str, x)) for x in walks]

    if os.path.exists(related_file_save_path+'axioms.txt'):
        for line in open(related_file_save_path+'axioms.txt').readlines():
            axiom_sentence = [item for item in line.strip().split()]
            axiom_sentences.append(axiom_sentence)

    uri_sentences = rw_sentences + axiom_sentences

    entity2annotations_dict = projection.entity_to_all_annotations_dict
    entity_to_text_dict = dict()
    for sentence in uri_sentences:
        for i, uri in enumerate(sentence):
            anno_temp = ""
            try:
                annos = entity2annotations_dict[uri]
                max_len = 0
                for anno in annos:
                    if len(anno) > max_len:
                        anno_temp = anno
                        max_len = len(anno)
            except:
                anno_temp = label_item(item=uri, uri_labels_dict=uri_labels_dict)
                anno_temp = " ".join(anno_temp)
            if not isinstance(anno_temp, str) or not anno_temp.strip():
                anno_temp = " ".join(
                    label_item(item=uri, uri_labels_dict=uri_labels_dict)
                )
            if uri not in entity_to_text_dict:
                entity_to_text_dict[uri] = anno_temp

    def get_entity_text(uri):
        text = entity_to_text_dict.get(uri)
        if not isinstance(text, str) or not text.strip():
            entity_to_text_dict[uri] = " ".join(
                label_item(item=uri, uri_labels_dict=uri_labels_dict)
            )
        return entity_to_text_dict[uri]

    rw_sentences = list()
    rw = Random_Walk(rdf_file_path=related_file_save_path+'subgraphs/subclassof.xml', walk_depth=4, classes=classes)
    walks = rw.get_walks()
    rw_sentences += [list(map(str, x)) for x in walks]
    subclassof_anno_sentences = list()
    for sentence in rw_sentences:
        if len(sentence) < 3:
            continue
        temp_list = [get_entity_text(uri) for uri in sentence]
        subclassof_anno_sentences.append(temp_list)
    with open(related_file_save_path+'subgraphs/subclassof_anno_sentences.txt', 'w') as f:
        for sentence in subclassof_anno_sentences:
            f.write(" [SEP] ".join(sentence) + '\n')

    rw_sentences = list()
    rw = Random_Walk(rdf_file_path=related_file_save_path+'subgraphs/class_props.xml', walk_depth=4, classes=classes)
    walks = rw.get_walks()
    rw_sentences += [list(map(str, x)) for x in walks]
    class_props_anno_sentences = list()
    for sentence in rw_sentences:
        if len(sentence) < 3:
            continue
        temp_list = [get_entity_text(uri) for uri in sentence]
        class_props_anno_sentences.append(temp_list)
    with open(related_file_save_path+'subgraphs/class_props_anno_sentences.txt', 'w') as f:
        for sentence in class_props_anno_sentences:
            f.write(" [SEP] ".join(sentence) + '\n')

    rw_sentences = list()
    rw = Random_Walk(rdf_file_path=related_file_save_path+'subgraphs/ind_type.xml', walk_depth=4, classes=individuals)
    walks = rw.get_walks()
    rw_sentences += [list(map(str, x)) for x in walks]
    ind_type_anno_sentences = list()
    for sentence in rw_sentences:
        if len(sentence) < 3:
            continue
        temp_list = [get_entity_text(uri) for uri in sentence]
        ind_type_anno_sentences.append(temp_list)
    with open(related_file_save_path+'subgraphs/ind_type_anno_sentences.txt', 'w') as f:
        for sentence in ind_type_anno_sentences:
            f.write(" [SEP] ".join(sentence) + '\n')

    rw_sentences = list()
    rw = Random_Walk(rdf_file_path=related_file_save_path+'subgraphs/obj_props.xml', walk_depth=4, classes=individuals)
    walks = rw.get_walks()
    rw_sentences += [list(map(str, x)) for x in walks]
    obj_props_anno_sentences = list()
    for sentence in rw_sentences:
        if len(sentence) < 3:
            continue
        temp_list = [get_entity_text(uri) for uri in sentence]
        obj_props_anno_sentences.append(temp_list)
    with open(related_file_save_path+'subgraphs/obj_props_anno_sentences.txt', 'w') as f:
        for sentence in obj_props_anno_sentences:
            f.write(" [SEP] ".join(sentence) + '\n')

    rw_sentences = list()
    rw = Random_Walk(rdf_file_path=related_file_save_path+'subgraphs/data_props.xml', walk_depth=4, classes=individuals)
    walks = rw.get_walks()
    rw_sentences += [list(map(str, x)) for x in walks]
    data_props_anno_sentences = list()
    for sentence in rw_sentences:
        if len(sentence) < 3:
            continue
        temp_list = list()
        for uri in sentence:
            temp_list.append(get_entity_text(uri))
        data_props_anno_sentences.append(temp_list)
    with open(related_file_save_path+'subgraphs/data_props_anno_sentences.txt', 'w') as f:
        for sentence in data_props_anno_sentences:
            f.write(" [SEP] ".join(sentence) + '\n')

    axiom_anno_sentences = list()
    for sentence in axiom_sentences:
        if len(sentence) < 3:
            continue
        temp_list = list()
        for uri in sentence:
            temp_list.append(get_entity_text(uri))
        axiom_anno_sentences.append(temp_list)
    with open(related_file_save_path+'subgraphs/axiom_anno_sentences_sep.txt', 'w') as f:
        for sentence in axiom_anno_sentences:
            f.write(" [SEP] ".join(sentence) + '\n')

    all_anno_sentences = subclassof_anno_sentences + class_props_anno_sentences + ind_type_anno_sentences + obj_props_anno_sentences + data_props_anno_sentences
    all_anno_sentences = set([" [SEP] ".join(sentence) for sentence in all_anno_sentences])
    with open(related_file_save_path+'subgraphs/all_anno_sentences_sep.txt', 'w') as f:
        for sentence in all_anno_sentences:
            f.write(sentence + '\n')

    classes = projection.get_classes()
    classes_anno_list = list()
    for uri in classes:
        classes_anno_list.append(get_entity_text(uri))

    with open(related_file_save_path+'entity_to_text_dict.pkl', 'wb') as f:
        pickle.dump(entity_to_text_dict, f)

    with open(related_file_save_path+'subgraphs/all_anno_sentences_sep.txt', 'a') as f:
        for ele in classes_anno_list:
            to_write = f'{ele} [SEP] subclassof [SEP] {ele}'
            f.write(to_write + '\n')

    schema_view_data_path = args.schema_view_data_path

    try:
        schema_file_path = schema_view_data_path

        if os.path.exists(schema_file_path):
            schema_sentences = []

            with open(schema_file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        parts = line.split('\t')
                        if len(parts) >= 3:
                            entity, relation, category = parts[0], parts[1], parts[2]

                            try:
                                entity_text = entity_to_text_dict.get(entity, label_item_simple(entity))
                                category_text = entity_to_text_dict.get(category, label_item_simple(category))
                                relation_text = "ifc schema type"

                                sentence = f"{entity_text} [SEP] {relation_text} [SEP] {category_text}"
                                schema_sentences.append(sentence)

                            except Exception as e:
                                continue

            if schema_sentences:
                with open(related_file_save_path+'subgraphs/all_anno_sentences_sep.txt', 'a', encoding='utf-8') as f:
                    for sentence in schema_sentences:
                        f.write(sentence + '\n')

    except Exception as e:
        pass

    try:
        xml_file_path = ontology_file_path
        target_file_path = related_file_save_path + 'subgraphs/all_anno_sentences_sep.txt'
        training_triples_path = os.path.join(
            related_file_save_path, 'triple_train_with_owl2vec.txt'
        )
        held_out_triples_paths = [
            os.path.join(related_file_save_path, 'triple_valid_with_owl2vec.txt'),
            os.path.join(related_file_save_path, 'triple_test_with_owl2vec.txt'),
        ]

        skip_chain_count = generate_and_append_skip_chains(
            xml_file_path=xml_file_path,
            output_file_path=target_file_path,
            entity_to_text_dict=entity_to_text_dict,
            count=getattr(args, 'subclass_skip_chain_count', 1000),
            training_triples_path=training_triples_path,
            held_out_triples_paths=held_out_triples_paths
        )

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise
    print('semantics-aware multi-view partitioning phase completed')

if step_option == "fine_tune":
    training_source_data = list()
    held_out_triples = None
    valid_held_out_entity_uris = set()
    test_held_out_entity_uris = set()
    held_out_entity_uris = set()
    if getattr(args, "held_out_triples", False):
        valid_triples_path = os.path.join(
            related_file_save_path, "triple_valid_with_owl2vec.txt"
        )
        test_triples_path = os.path.join(
            related_file_save_path, "triple_test_with_owl2vec.txt"
        )
        entity_to_text_dict_path = os.path.join(
            related_file_save_path, "entity_to_text_dict.pkl"
        )
        _, valid_uri_triples = load_uri_triples(valid_triples_path)
        _, test_uri_triples = load_uri_triples(test_triples_path)
        valid_held_out_entity_uris = {
            uri
            for subject, _, object_ in valid_uri_triples
            for uri in (subject, object_)
        }
        test_held_out_entity_uris = {
            uri
            for subject, _, object_ in test_uri_triples
            for uri in (subject, object_)
        }
        held_out_entity_uris = valid_held_out_entity_uris.union(
            test_held_out_entity_uris
        )
        valid_raw_count, valid_held_out_triples = load_textualized_held_out_triples(
            valid_triples_path, entity_to_text_dict_path
        )
        test_raw_count, test_held_out_triples = load_textualized_held_out_triples(
            test_triples_path, entity_to_text_dict_path
        )
        held_out_triples = valid_held_out_triples.union(test_held_out_triples)
        print(
            "Validation triples loaded: {}, unique textualized triples: {}".format(
                valid_raw_count, len(valid_held_out_triples)
            )
        )
        print(
            "Test triples loaded: {}, unique textualized triples: {}".format(
                test_raw_count, len(test_held_out_triples)
            )
        )
        print(
            "Combined unique held-out evaluation triples: {}".format(
                len(held_out_triples)
            )
        )

    all_anno_path = os.path.join(
        related_file_save_path, "subgraphs", "all_anno_sentences_sep.txt"
    )
    axiom_anno_path = os.path.join(
        related_file_save_path, "subgraphs", "axiom_anno_sentences_sep.txt"
    )
    all_anno_data, all_anno_removed, all_anno_matches = load_structured_corpus(
        all_anno_path, held_out_triples
    )
    axiom_anno_data, axiom_anno_removed, axiom_anno_matches = load_structured_corpus(
        axiom_anno_path, held_out_triples
    )
    training_source_data.extend(all_anno_data)
    training_source_data.extend(axiom_anno_data)

    if held_out_triples is not None:
        matched_held_out_triples = all_anno_matches.union(axiom_anno_matches)
        matched_valid_triples = matched_held_out_triples.intersection(
            valid_held_out_triples
        )
        matched_test_triples = matched_held_out_triples.intersection(
            test_held_out_triples
        )
        total_removed = all_anno_removed + axiom_anno_removed
        print(
            "Held-out filtering removed {} samples from all_anno_sentences_sep.txt".format(
                all_anno_removed
            )
        )
        print(
            "Held-out filtering removed {} samples from axiom_anno_sentences_sep.txt".format(
                axiom_anno_removed
            )
        )
        print(
            "Held-out filtering removed {} samples in total".format(total_removed)
        )
        print(
            "Matched validation triples: {}/{}; matched test triples: {}/{}; "
            "matched unique evaluation triples: {}/{}".format(
                len(matched_valid_triples),
                len(valid_held_out_triples),
                len(matched_test_triples),
                len(test_held_out_triples),
                len(matched_held_out_triples),
                len(held_out_triples),
            )
        )
    description_file_path = related_file_save_path + 'ifc_descriptions_extraction.json'
    description_file_exist = os.path.exists(description_file_path)
    descriptions = []
    if description_file_exist:
        with open(description_file_path, 'r', encoding='utf-8') as f:
            try:
                desc_data = json.load(f)
            except (json.JSONDecodeError, UnicodeDecodeError):
                desc_data = {}
        if not isinstance(desc_data, dict):
            desc_data = {}

        description_items = [
            (uri, description)
            for uri, description in desc_data.items()
            if isinstance(description, str) and description.strip()
        ]
        if held_out_entity_uris:
            description_count_before_filter = len(description_items)
            description_items = filter_held_out_description_items(
                description_items,
                held_out_entity_uris,
            )
            print(
                "Held-out filtering removed {} descriptions; {} remain".format(
                    description_count_before_filter - len(description_items),
                    len(description_items),
                )
            )

        descriptions = [
            description.replace('\n', ' ')
            for _, description in description_items
        ]

    tokenizer = AutoTokenizer.from_pretrained(lm_file_path)
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=True,
        mlm_probability=args.lm_fine_tune_mlm_probability,
        pad_to_multiple_of=8,
    )
    bert_dataset = MLMDataset(
        training_source_data,
        descriptions,
        tokenizer,
        structured_max_length=64,
        description_chunk_length=96,
        description_chunk_stride=16,
    )
    batch_sampler = LengthBucketBatchSampler(
        bert_dataset.lengths,
        batch_size=args.fine_tune_batch_size,
        drop_last=False,
        seed=repro_seed,
    )
    bert_dataloader = DataLoader(
        bert_dataset,
        batch_sampler=batch_sampler,
        collate_fn=data_collator,
        num_workers=args.lm_fine_tune_num_workers,
        pin_memory=True,
        worker_init_fn=make_worker_init_fn(repro_seed),
    )

    bert_config = BertConfig.from_pretrained(lm_file_path)
    model = PretrainBertForMLM(bert_config, lm_file_path, device)
    model.to(device)

    args_1 = dict()
    args_1['lr'] = args.fine_tune_lr
    args_1['epochs'] = args.fine_tune_epochs
    args_1['batch_size'] = args.fine_tune_batch_size
    args_1['model_save_base_path'] = related_file_save_path + args.lm_save_path
    args_1['train_records_save_base_path'] = related_file_save_path + args.lm_fine_tune_records_save_path
    model.pre_training(bert_dataloader, args_1)

if step_option == "multi_task":
    required_split_files = [
        related_file_save_path + 'triple_train_with_owl2vec.txt',
        related_file_save_path + 'triple_valid_with_owl2vec.txt',
        related_file_save_path + 'triple_test_with_owl2vec.txt',
    ]
    for split_file in required_split_files:
        if not os.path.isfile(split_file) or os.path.getsize(split_file) == 0:
            raise FileNotFoundError(
                'Fixed split file is missing or empty: {}'.format(split_file)
            )

    if args.is_extract_embedding:
        Helper.knowledge_extraction(args, device)

    nodes = OrderedSet()
    edges = OrderedSet()
    with open(related_file_save_path+'nodes.txt', 'r') as f:
        for node in f.readlines():
            nodes.add(node.replace('\n', ''))
    with open(related_file_save_path+'edges.txt', 'r') as f:
        for edge in f.readlines():
            edges.add(edge.replace('\n', ''))

    with open(related_file_save_path + args.embeddings_save_file_name, 'rb') as f:
        embedding_dict = pickle.load(f)

    entity_embeddings = list()
    relation_embeddings = list()
    for node in nodes:
        embedding = embedding_dict[node]
        entity_embeddings.append(embedding)
    for edge in edges:
        embedding = embedding_dict[edge]
        relation_embeddings.append(embedding)

    args.num_ent = len(nodes)
    args.num_rel = len(edges)

    entity2idx = {e: idx for idx, e in enumerate(nodes)}
    relation2idx = {r: idx for idx, r in enumerate(edges)}
    relation2idx.update({rel + '_reverse': idx + len(relation2idx) for idx, rel in enumerate(edges)})
    idx2entity = {value: key for key, value in entity2idx.items()}
    idx2relation = {value: key for key, value in relation2idx.items()}

    model = MTL(entity_embeddings, relation_embeddings, idx2entity, idx2relation, args, device)
    model.to(device)

    train_triples = []
    valid_triples = []
    test_triples = []
    with open(related_file_save_path+'triple_train_with_owl2vec.txt') as f:
        for line in f.readlines():
            triple_list = line.replace('\n', '').split('\t')
            train_triples.append(triple_list)
    with open(related_file_save_path+'triple_valid_with_owl2vec.txt') as f:
        for line in f.readlines():
            triple_list = line.replace('\n', '').split('\t')
            valid_triples.append(triple_list)
    with open(related_file_save_path+'triple_test_with_owl2vec.txt') as f:
        for line in f.readlines():
            triple_list = line.replace('\n', '').split('\t')
            test_triples.append(triple_list)

    Helper.get_entities_and_props(related_file_save_path+'entities_props_dict.pkl', related_file_save_path + args.ontology_name + ontology_file_name_suffix)

    selected_tasks = getattr(args, 'selected_tasks', [1, 2, 3])
    eval_neg_seed = int(getattr(args, 'eval_neg_seed', getattr(args, 'split_seed', 42)))
    ontology_result_path = (
        related_file_save_path + args.ontology_name + ontology_file_name_suffix
    )
    valid_eval_triples, valid_eval_negatives = load_or_create_fixed_eval_negatives(
        valid_triples, entity2idx, selected_tasks, eval_neg_seed, 'valid',
        related_file_save_path, ontology_result_path,
    )
    test_eval_triples, test_eval_negatives = load_or_create_fixed_eval_negatives(
        test_triples, entity2idx, selected_tasks, eval_neg_seed, 'test',
        related_file_save_path, ontology_result_path,
    )

    train_dataset = MTL_Train_Dataset(train_triples, entity2idx, relation2idx, selected_tasks)
    valid_dataset = MTL_Valid_Dataset(valid_triples, entity2idx, relation2idx, selected_tasks)
    test_dataset = MTL_Evaluate_Dataset(
        test_eval_triples, entity2idx, relation2idx, args,
        neg_sample_ratio=1, selected_tasks=selected_tasks,
        fixed_negatives=test_eval_negatives)
    worker_init_fn = make_worker_init_fn(repro_seed)
    train_generator = torch.Generator()
    train_generator.manual_seed(repro_seed)
    valid_generator = torch.Generator()
    valid_generator.manual_seed(repro_seed + 1)
    test_generator = torch.Generator()
    test_generator.manual_seed(repro_seed + 2)
    train_batch_size = max(1, int(args.batch) // 2)
    train_dataloader = DataLoader(train_dataset, train_batch_size, shuffle=True, num_workers=args.mtl_num_workers, collate_fn=Helper.custom_train_dataloader_collate_func, pin_memory=True, generator=train_generator, worker_init_fn=worker_init_fn)
    valid_dataloader = DataLoader(valid_dataset, args.batch*2, shuffle=True, num_workers=args.mtl_num_workers, collate_fn=Helper.custom_valid_dataloader_collate_func, pin_memory=True, generator=valid_generator, worker_init_fn=worker_init_fn)
    test_dataloader = DataLoader(test_dataset, 1, shuffle=True, num_workers=args.mtl_num_workers, collate_fn=Helper.custom_evaluate_dataloader_collate_func, pin_memory=True, generator=test_generator, worker_init_fn=worker_init_fn)

    task_names = Helper.task_name_dict

    task_stats = defaultdict(lambda: {'train_pos': 0, 'valid_pos': 0, 'test_pos': 0, 'test_neg': 0})

    for triple in train_dataset.data:
        try:
            t_type = Helper.judge_triple_type(triple)
            task_stats[t_type]['train_pos'] += 1
        except Exception as e:
            pass

    for triple in valid_dataset.data:
        try:
            t_type = Helper.judge_triple_type(triple)
            task_stats[t_type]['valid_pos'] += 1
        except Exception as e:
            pass

    for _, label, t_type in test_dataset.samples:
        if label == 1:
            task_stats[t_type]['test_pos'] += 1
        else:
            task_stats[t_type]['test_neg'] += 1

    selection_dataset = MTL_Evaluate_Dataset(
        valid_eval_triples, entity2idx, relation2idx, args,
        neg_sample_ratio=1, selected_tasks=selected_tasks,
        fixed_negatives=valid_eval_negatives)
    selection_dataloader = DataLoader(
        selection_dataset, 1, shuffle=False,
        num_workers=args.mtl_num_workers,
        collate_fn=Helper.custom_evaluate_dataloader_collate_func)

    epoch_losses = model.run_training(train_dataloader, valid_dataloader, selection_dataloader)

    best_model_path = related_file_save_path + args.mtl_model_save_path + 'MTL_best.pth'
    if os.path.isfile(best_model_path):
        model = torch.load(best_model_path, map_location=device, weights_only=False)
        model.to(device)

    model.evaluate(test_dataloader)
