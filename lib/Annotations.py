

class Annotations(object):

    def __init__(self):

        self.main_label_uris = set()
        self.synonym_label_uris = set()
        self.lexical_annotation_uris = set()

        self.main_label_uris.add("http://www.w3.org/2000/01/rdf-schema#label")
        self.main_label_uris.add("http://www.w3.org/2004/02/skos/core#prefLabel")
        self.main_label_uris.add("http://purl.obolibrary.org/obo/IAO_0000111")
        self.main_label_uris.add("http://purl.obolibrary.org/obo/IAO_0000589")

        self.synonym_label_uris.add("http://www.geneontology.org/formats/oboInOwl#hasRelatedSynonym")
        self.synonym_label_uris.add("http://www.geneontology.org/formats/oboInOwl#hasExactSynonym")
        self.synonym_label_uris.add("http://purl.bioontology.org/ontology/SYN#synonym")
        self.synonym_label_uris.add("http://scai.fraunhofer.de/CSEO#Synonym")
        self.synonym_label_uris.add("http://purl.obolibrary.org/obo/synonym")
        self.synonym_label_uris.add("http://ncicb.nci.nih.gov/xml/owl/EVS/Thesaurus.owl#FULL_SYN")
        self.synonym_label_uris.add("http://www.ebi.ac.uk/efo/alternative_term")
        self.synonym_label_uris.add("http://ncicb.nci.nih.gov/xml/owl/EVS/Thesaurus.owl#Synonym")
        self.synonym_label_uris.add("http://bioontology.org/projects/ontologies/fma/fmaOwlDlComponent_2_0#Synonym")
        self.synonym_label_uris.add("http://www.geneontology.org/formats/oboInOwl#hasDefinition")
        self.synonym_label_uris.add("http://bioontology.org/projects/ontologies/birnlex#preferred_label")
        self.synonym_label_uris.add("http://bioontology.org/projects/ontologies/birnlex#synonyms")
        self.synonym_label_uris.add("http://www.w3.org/2004/02/skos/core#altLabel")
        self.synonym_label_uris.add("https://cfpub.epa.gov/ecotox#latinName")
        self.synonym_label_uris.add("https://cfpub.epa.gov/ecotox#commonName")
        self.synonym_label_uris.add("https://www.ncbi.nlm.nih.gov/taxonomy#scientific_name")
        self.synonym_label_uris.add("https://www.ncbi.nlm.nih.gov/taxonomy#synonym")
        self.synonym_label_uris.add("https://www.ncbi.nlm.nih.gov/taxonomy#equivalent_name")
        self.synonym_label_uris.add("https://www.ncbi.nlm.nih.gov/taxonomy#genbank_synonym")
        self.synonym_label_uris.add("https://www.ncbi.nlm.nih.gov/taxonomy#common_name")
        self.synonym_label_uris.add("http://purl.obolibrary.org/obo/IAO_0000118")

        self.lexical_annotation_uris.update(self.main_label_uris)
        self.lexical_annotation_uris.update(self.synonym_label_uris)

        self.lexical_annotation_uris.add("http://www.w3.org/2000/01/rdf-schema#comment")
        self.lexical_annotation_uris.add("http://www.geneontology.org/formats/oboInOwl#hasDbXref")
        self.lexical_annotation_uris.add("http://purl.org/dc/elements/1.1/description")
        self.lexical_annotation_uris.add("http://purl.org/dc/terms/description")
        self.lexical_annotation_uris.add("http://purl.org/dc/elements/1.1/title")
        self.lexical_annotation_uris.add("http://purl.org/dc/terms/title")
        self.lexical_annotation_uris.add("http://purl.obolibrary.org/obo/IAO_0000115")
        self.lexical_annotation_uris.add("http://purl.obolibrary.org/obo/IAO_0000600")
        self.lexical_annotation_uris.add("http://purl.obolibrary.org/obo/IAO_0000602")
        self.lexical_annotation_uris.add("http://purl.obolibrary.org/obo/IAO_0000601")

    def get_prefered_label_annotation_iris(self):
        return self.main_label_uris

    def get_synonyms_annotation_iris(self):
        return self.synonym_label_uris

    def get_lexical_annotation_iris(self):
        return self.lexical_annotation_uris
