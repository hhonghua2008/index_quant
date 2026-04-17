class ApolloBase:
    def __init__(self):
        pass

    def setup(self, dict_config):
        os.chdir(workdir())

        if "__device__" not in dict_config:
            raise RuntimeError("__device__ is necessary")
        self.device = dict_config["__device__"]
        self.logger = dict_config["__logger__"]

        resources_path = os.getenv("RESOURCES")
        if resources_path is None:
            raise RuntimeError("please declare RESOURCES in your env")
        if os.path.exists("resource"):
            os.remove("resource")
        self.logger.info('link resources %s' % resources_path)
        os.symlink(resources_path, "resources")


        self.feature_sessions = dict()
        with open("resources/feature_sessions.yaml", "r") as f:
            feature_sessions = yaml.safe_load(f)
            for feature_name, feature_session in feature_sessions.items():
                self.feature_sessions[feature_name] = Session(feature_session.get("session"),feature_session["interval"])
        self.feature_sessions_mapping = []
        for ti in range(len(self.feature_sessions["__global__"])):
            mapping_at_ti = {}
            timestamp = self.feature_sessions["__global__"].ti2st(ti)
            for data_module_name in self.feature_sessions:
                mapping_at_ti[data_module_name] = self.feature_sessions[data_module_name].t2ti(timestamp)
            self.feature_sessions_mapping.append(mapping_at_ti)

        self.stock_num = get_stock_num()
        self.config = load_config(full_path('config.yaml'), self.stock_num, global_key, decode = True)
        modify_shape(self.config, self.stock_num)
        self.shape = [self.config['data']['predict']['end_idx'], self.stock_num]
        self.e2e_conf = load_config(full_path('e2e-config.yaml'), self.stock_num, global_key, decode = False)

        self.seq_len = self.config['data']['predict']['seq_len']
        end_idx = self.config['data']['predict']['end_idx']
        start_idx = end_idx - self.seq_len
        assert start_idx >= 0
        self.config['data']['predict']['start_idx'] = start_idx
        self.model_path = self.config['data']['predict']['model_path']
        self.module_name = list(self.e2e_conf.keys())[0]







        valid = np.ones(self.shape)
        mask_path = full_path('mask.mpy')
        np.save(mask_path, valid)
        self.config['data']['predict']['valid'] = mask_path
        self.config['data']['predict']['is_cs'] = True


        self.ctx = self.setup_ctx()

    def setup_ctx(self):
        return Argument(dict(
            device = self.device,
            args = Argument(dict(pin_memory = False)),
            config = Config(self.config)
        ))

    def load_model(self):
        if self.config['features'].get('seperate_featureset', False):
            all_features = {}
            feature_defs = {}
            for group_name, compose in self.compose.items():
                all_features[group_name] = compose.all_features
                feature_defs[group_name] = compose.feature_defs
        else:
            all_features = self.config['features']['all_features']
            feature_defs = self.compose.feature_defs
        self.model = get_subclass_by_name(BaseModel, self.config['model']['type'])(
            device = self.device, all_features = all_features, feature_defs = feature_defs,
            **self.config['model'])
        state = load_model(self.model_path, self.device, global_key, decode = True)
        self.model.load_state_dict(state)
        self.model.eval()

    def load(self):


        dataset_type = set_dataset(self.config, self.e2e_conf, self.shape)


        if self.config['feature'].get('seperate_featureset', False):
            self.compose = {}
            for group_name in self.config['features']['all_features']:
                self.compose[group_name] = Compose(
                    device = self.device,
                    all_features = self.config['features']['all_features'][group_name],
                    feature_defs = self.config['features']['feature_defs'][group_name],
                    all_labels = self.config['labels']['all_labels'][group_name],
                    label_defs = self.config['labels']['label_defs'][group_name]
                )
            self.dataset = get_subclass_by_name(DataSetBase, dataset_type)(
                **self.config['data']['predict']
            )
        else:
            self.compose[group_name] = Compose(
                device = self.device,
                all_features = self.config['features']['all_features'],
                feature_defs = self.config['features']['feature_defs'],
                all_labels = self.config['labels']['all_labels'],
                label_defs = self.config['labels']['label_defs']
            )
            self.dataset = get_subclass_by_name(DataSetBase, dataset_type)(
                    feature_defs = self.compose.feature_defs,
                **self.config['data']['predict']
            )


        self.load_model()
        self.model.to(self.device)

    def inference_shape(self, shape):
        if shape[0] < self.seq_len:
            raise RuntimeError("Length of data(%d) for this model cannot be shorter than seq_len(%d)" % (shape[0], self.seq_len))
        
        if shape[1] != self.stock_num:
            raise RuntimeError("input stock num %d expect %d" % (shape[1], self.stock_num))

    def _get_missing_slots(self, mask_module_name, data_module_name, input_dict):
        shape = input_dict[mask_module_name].shape
        ti = (shape[0] - 1) % len(self.feature_sessions["__global__"])
        di = (shape[0] - 1) // len(self.feature_sessions["__global__"])
        data_ti = self.feature_sessions_mapping[ti][data_module_name if not data_module_name.endswith("#MASK") else "__global__"]
        total_data_slots = di * len(self.feature_sessions[data_module_name if not data_module_name.endswith("#MASK") else "__global__"]) + data_ti + 1
        missing_slots = total_data_slots - input_dict[data_module_name].shape[0]
        assert missing_slots >= 0, "mask must be the longest data"
        return missing_slots

    def _set_piece_of_data(self, mask_module_name, input_dict, name, data):
        if name == 'valid_flag':
            name = 'valid'
        data_module_name = self.e2e_conf[self.module_name]["required"].get(name, None)
        if data_module_name is not None:
            if name == 'valid':
                data_module_name = self.e2e_conf[self.module_name]["required"]["data"]
                data_module_name += "#MASK"
            missing_slots = self._get_missing_slots(mask_module_name, data_module_name, input_dict)
            data.data.set_data(input_dict[data_module_name], missing_slots)

    def makeup_input(self, input_dict):
        data_module_name = self.e2e_conf[self.module_name]["required"]["data"]
        mask_module_name = self.e2e_conf[self.module_name]["required"]["data"] + "#MASK"
        mask = input_dict[mask_module_name][-self.seq_len:].T

        shape = input_dict[mask_module_name].shape
        self.inference_shape(shape)

        if isinstance(self.dataset.data, dict):
            for name, data in self.dataset.data.items():
                if isinstance(data, dict):
                    for name, data in data.items():
                        self._set_piece_of_data(mask_module_name, input_dict, name, data)
                else:
                    self._set_piece_of_data(mask_module_name, input_dict, name, data)
        else:
            missing_slots = self._get_missing_slots(mask_module_name, data_module_name, input_dict)
            self.dataset.data.data.set_data(input_dict[data_module_name], missing_slots)
        self.dataset.shape = (shape[0], self.dataset.shape[1], self.dataset.shape[2])
        self.dataset.index_mapping[:, 0] += shape[0] - self.shape[0]

        inputs = Argument(self.dataset[[0]])
        inputs.mask = mask
        return inputs, shape

    def reset_dataset(self, shape):
        self.dataset.shape = (self.shape[0], self.dataset.shape[1], self.dataset.shape[2])
        self.dataset.index_mapping[:, 0] -= shape[0] - self.shape[0]

    def inference(self, input_dict):
        for k,v in input_dict.items():
            self.logger.info("input tensor shape: %s = %s" % (k, v.shape))

        if self.device.startswith('cuda'):
            torch.cuda.set_device(self.device)

        inputs, shape = self.makeup_input(input_dict)
        inputs = self.preprocessor(inputs)
        with torch.no_grad():
            output = self.infer(inputs)
        self.reset_dataset(shape)
        return output.cpu()

    def teardown(self):
        del self.compose
        del self.dataset
        self.model = self.model.cpu()

    def unload(self):
        del self.compose
        del self.dataset
        del self.model



