



import json
import copy
import yaml
import pickle

from atom.utils.common import ConstValue
from atom.utils.error import YamlAttrNotFound


JSON_SUFFIX = ConstValue(["json"])
YAML_SUFFIX = ConstValue(["yml", "yaml"])
PICKLE_SUFFIX = ConstValue(["pkl", "pickle"])


def get_config_parser(path):
    base = ParserBase(path)
    if base.suffix in JSON_SUFFIX.value:
        return JsonParser(path)
    elif base.suffix in YAML_SUFFIX.value:
        return YamlParser(path)
    elif base.suffix in PICKLE_SUFFIX.value:
        return PickleParser(path)
    else:
        return None


class ParserBase:






    def __init__(self, path):
        self.path = path
        pos = self.path.rfind(".")
        self.suffix = self.path[pos:][1:].lower()


class YamlParser(ParserBase):





    def __init__(self, path):
        super(YamlParser, self).__init__(path)
        assert self.suffix in YAML_SUFFIX.value, f"error yaml parser can not deal " \
                f"with such kind of file with suffix: {self.suffix}"

    def parse(self):
        try:
            with open(self.path, 'r') as f:
                obj = yaml.load(f, Loader = yaml.FullLoader)
            return obj
        except IOError:
            err_msg = "Yaml config file '{}' does not exist!".format(self.path)
            raise Exception(err_msg)


class JsonParser(ParserBase):





    def __init__(self, path):
        super(JsonParser, self).__init__(path)
        assert self.suffix in JSON_SUFFIX.value, f"error json parser can not deal " \
                f"with such kind of file with suffix: {self.suffix}"

    def parse(self):
        try:
            with open(self.path, 'r') as f:
                obj = json.load(f)
            return obj
        except IOError:
            err_msg = "json config file '{}' does not exist!".format(self.path)
            raise Exception(err_msg)


class PickleParser(ParserBase):





    def __init__(self, path):
        super(PickleParser, self).__init__(path)
        assert self.suffix in PICKLE_SUFFIX.value, f"error pickle parser can not deal " \
                f"with such kind of file with suffix: {self.suffix}"

    def parse(self):
        try:
            with open(self.path, 'r') as f:
                obj = pickle.load(f)
            return obj
        except IOError:
            err_msg = "json config file '{}' does not exist!".format(self.path)
            raise Exception(err_msg)


