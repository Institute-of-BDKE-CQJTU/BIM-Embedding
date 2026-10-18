from owlready2 import *


class Access(object):

    def __init__(self, ontology_file_path):
        self.ontology_file_path = ontology_file_path


    def load_ontology(self):
        self.onto = get_ontology(self.ontology_file_path).load()

        self.graph = default_world.as_rdflib_graph()
        print("ontology loaded")

    
    def query_graph(self, sparql):
        results = self.graph.query(sparql)

        return list(results)
    

    def get_object_properties(self):
        return self.onto.object_properties()
    

    def get_data_properties(self):
        return self.onto.data_properties()
    

    def get_annotation_properties(self):
        return self.onto.annotation_properties()
    

    def get_classes(self):
        return self.onto.classes()
    

    def get_individuals(self):
        return self.onto.individuals()