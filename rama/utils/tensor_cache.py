import torch
from collections import OrderedDict


class TensorCache:
    def __init__(self, universe, capacity=1000, device = "cuda"):
        self.universe = {}
        for name, value in universe.items():
            if isinstance(value, torch.Tensor):
                self.universe[name] = value.cpu()
            else:
                self.universe[name] = value

        self.capacity = capacity
        self.cache = OrderedDict()
        self.device = device


    def __getitem__(self, name):
        if isinstance(self.universe[name], torch.Tensor):
            if name not in self.cache:
                if len(self.cache) >= self.capacity:
                    self.cache.popitem(last = False)
                self.cache[name] = self.universe[name].to(self.device)
            self.cache.move_to_end(name)
            return self.cache[name]
        else:
            return self.universe[name]


    def __setitem__(self, name, value):
        if isinstance(value, torch.Tensor):
            self.universe[name] = value.cpu()
        else:
            self.universe[name] = value
        self.__getitem__(name)


    def __len__(self):
        return len(self.universe)


    def __contains__(self, name):
        return name in self.universe

    
    def get(self, name):
        if name in self.universe:
            return self.__getitem__(name)
        else:
            return None


    def clear(self):
        self.cache.clear()


