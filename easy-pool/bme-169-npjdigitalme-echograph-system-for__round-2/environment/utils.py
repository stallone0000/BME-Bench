def tokenize(text):
    # Split the text into words
    words = text.split()
    # Remove the period at the end of each word, if present
    words = [word.rstrip('.') for word in words]
    # Initialize a list to store the tokenized words
    tokenized_words = []
    # Loop through each word in the list of words
    for word in words:
        # Check if the word contains the pattern "/"
        if "/" in word:
            # Split the word based on the "/" symbol
            parts = word.split("/")
            # Add the split parts to the tokenized words list
            tokenized_words.extend(parts)
        # Check if the word contains the pattern ">"
        elif ">" in word:
            # Split the word based on the ">" symbol
            parts = word.split(">")
            # Add the first part to the tokenized words list
            tokenized_words.append(parts[0])
            # Add the second part to the tokenized words list with the ">" symbol
            tokenized_words.append(">" + parts[1])
        else:
            # If the word does not contain "/" or ">", add it directly to the tokenized words list
            tokenized_words.append(word)
    return tokenized_words


def get_entity(n, r, s):
    """Gets the entities for individual reports

    Args:
        n: list of entities in the report
        r: list of relations in the report
        s: list containing tokens of the sentence

    Returns:
        dict_entity: Dictionary containing the entites in the format similar to train.json

    """

    dict_entity = {}
    rel_list = [item[0:2] for item in r]
    ner_list = [item[0:2] for item in n]
    for idx, item in enumerate(n):
        temp_dict = {}
        start_idx, end_idx, label = item[0], item[1], item[2]
        temp_dict["tokens"] = " ".join(s[start_idx: end_idx + 1])
        temp_dict["label"] = label
        temp_dict["start_ix"] = start_idx
        temp_dict["end_ix"] = end_idx
        rel = []
        relation_idx = [
            i for i, val in enumerate(rel_list) if val == [start_idx, end_idx]
        ]
        for i, val in enumerate(relation_idx):
            obj = r[val][2:4]
            lab = r[val][4]
            try:
                object_idx = ner_list.index(obj) + 1
            except ValueError:
                continue
            rel.append([lab, str(object_idx)])
        temp_dict["relations"] = rel
        dict_entity[str(idx + 1)] = temp_dict

    return dict_entity
