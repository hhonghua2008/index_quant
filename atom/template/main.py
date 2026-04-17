if __name__ == '__main__':
    m = ApolloPythonModel()
    config = dict()
    config["__device__"] = "cuda:0"
    config["__logger__"] = logging
    os.environ["RESOURCES"] = "/scratch/.../resources"
    m.setup(config)
    m.load()
    input_dict = dict()
    for path in list(os.popen("ls /scratch/.../features")):
        name = path.strip()[:-4]
        path = "/scratch/.../features/" + path.strip()
        arr = torch.tensor(np.load(path), device = config["__device__"])
        input_dict[name] = arr

    t1 = time.time()
    out = m.inference(input_dict)
    t2 = time.time()
    out = m.inference(input_dict)
    np.save(os.path.dirname(os.path.abspath(__file__)) + '/' + 'pred.npy', out)
    print(t2 * 1000 - t1 * 1000)
