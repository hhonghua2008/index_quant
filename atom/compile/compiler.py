



import os
import sys
import hashlib

from atom.compile.config import Config
from atom.compile.checker import Checker
from atom.compile.parser import get_config_parser

class Compiler:



    _instance = None

    def __init__(self, path):
        """Initialize Compiler with config file path.
        
        Args:
            path: Path to the configuration file
            
        Raises:
            RuntimeError: If config file has changed since last compilation
        """
        if Compiler._instance is None:
            self.path = path
        else:
            with open(path, "rb") as fp:
                new_md5 = hashlib.md5(fp.read()).hexdigest()
            if new_md5 != Compiler._instance.md5:
                raise RuntimeError(f"config file({path}) had changed, init "
                        "compiler failed!")

    def _resolve_iter(self, obj):
        if isinstance(obj, list):
            for k, sub_obj in enumerate(obj):
                yield k, sub_obj
        elif isinstance(obj, dict):
            for k in obj:
                yield k, obj[k]

    def compile(self):
        if Compiler._instance is None:

            parser = get_config_parser(self.path)
            if parser is None:
                raise NotImplementedError(f"unsupported file-type: {self.path}")
            obj = parser.parse()
            
            def _resolve(obj):
                for k, sub_obj in self._resolve_iter(obj):
                    if isinstance(sub_obj, str):
                        sub_parser = get_config_parser(sub_obj)
                        if sub_parser:
                            obj[k] = sub_parser.parse()
                    elif isinstance(sub_obj, dict) or isinstance(sub_obj, list):
                        obj[k] = _resolve(sub_obj)
                return obj
            obj = _resolve(obj)

            Compiler._instance = Config(obj)
            with open(self.path, "rb") as fp:
                Compiler._instance.md5 = hashlib.md5(fp.read()).hexdigest()
        return Compiler._instance
