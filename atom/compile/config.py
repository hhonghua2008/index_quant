



import yaml
import copy

from atom.utils.error import YamlAttrNotFound


class Config:




    def __init__(self, obj):
        self.data = obj

    def get(self, attr = ''):







        ans = self.data
        if attr:
            for a in attr.split('.'):
                if a not in ans:
                    err_msg = "Yaml attribute '{}' not found!".format(attr)
                    raise YamlAttrNotFound(err_msg)
                else:
                    ans = ans[a]
        return copy.deepcopy(ans)
