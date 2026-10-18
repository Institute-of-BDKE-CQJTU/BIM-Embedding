import re
from nltk import word_tokenize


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


def pre_process_words(words):
    text = ' '.join([re.sub(r'https?:\/\/.*[\r\n]*', '', word, flags=re.MULTILINE) for word in words])
    tokens = word_tokenize(text)
    processed_tokens = [token.lower() for token in tokens]
    return processed_tokens


def label_item(item, uri_labels_dict):
    if item in uri_labels_dict:
        return uri_labels_dict[item]
    elif item.startswith('http://www.w3.org'):
        return [item.split('#')[1].lower()]
    elif item.startswith('http://') or item.startswith('https://'):
        return URI_parse(uri=item)
    else:
        return [item.lower()]


def label_item_simple(camel_string):
    text = camel_string.replace('_', ' ')
    
    matches = re.finditer('.+?(?:(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])|$)', text)
    words = []
    for m in matches:
        word = m.group(0).strip()
        if word:
            words.append(word.lower())
    
    return ' '.join(words)


