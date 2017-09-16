## A Complete Tutorial

This [tutorial](https://github.com/PaddlePaddle/book/blob/develop/mnist-client/README.md) is a step-by-step guide on how to create an online handwriting recognition application using a pre-trained MNIST model.

We provide more models that you can use to create innovative application.  Here they are

## 1. word2vec
model for [word2vec](https://github.com/PaddlePaddle/book/tree/develop/04.word2vec)

- [topology](https://s3.us-east-2.amazonaws.com/models.paddlepaddle/04.word2vec/inference_topology.pkl)
- [parameter](https://s3.us-east-2.amazonaws.com/models.paddlepaddle/04.word2vec/param.tar)
- [word dict](https://s3.us-east-2.amazonaws.com/models.paddlepaddle/04.word2vec/word_dict)
- [embedding_table](https://s3.us-east-2.amazonaws.com/models.paddlepaddle/04.word2vec/embedding_table)

### Introduction

This word2voctor is trained with Peen Treebank (PTB) (Tomas Mikolov’s pre-processed version) [dataset](https://github.com/PaddlePaddle/book/blob/develop/04.word2vec/README.md#dataset), with:

* [dict_size](https://s3.us-east-2.amazonaws.com/models.paddlepaddle/04.word2vec/word_dict) = 2073
* [embedding_table_shape](https://s3.us-east-2.amazonaws.com/models.paddlepaddle/04.word2vec/embedding_table) = 2073 * 32

We use a 32 length vector to represent the 2073 words in the [word dict](https://s3.us-east-2.amazonaws.com/models.paddlepaddle/04.word2vec/word_dict)

For example, the vector for `car` is
```
[ 0.0400588  -0.07227257 -0.01008025  0.0412856   0.05236901 -0.00305629
 -0.02562075  0.05809544 -0.0983207  -0.03831381 -0.02165721 -0.00594471
 -0.0108737  -0.02008658  0.00881707 -0.03615035  0.04222725  0.00186376
 -0.0141009  -0.07444919 -0.00793488 -0.01114874 -0.00760582 -0.10598755
  0.05497584 -0.03173126 -0.00453009  0.03014629 -0.00127008 -0.00617066
  0.06817502 -0.04245808]
```

### Demo code
We can get the Cosine Similarity of two words to judge if they have some relation or not.

```python
from scipy import spatial
import numpy

def load_dict_and_embedding():
    word_dict = dict()
    with open("word_dict", "r") as f:
        for line in f:
            key, value = line.strip().split(" ")
            word_dict[key] = value

    embeddings = numpy.loadtxt("embedding_table", delimiter=",")
    return word_dict, embeddings

# load word dict and embedding table
word_dict, embedding_table = load_dict_and_embedding()
 
print(spatial.distance.cosine(embedding_table[word_dict['car']], embedding_table[word_dict['world']]))
print(spatial.distance.cosine(embedding_table[word_dict['say']], embedding_table[word_dict['talking']]))
```

The result will be:

```text
# car vs world
0.0698071067872
# say vs talking
0.583393289346
```

That means `car` and `world` have little relationship with each other


## Image Classification
### Introduction
**running this model requires GPU support**

model for [image classification](https://github.com/PaddlePaddle/book/tree/develop/03.image_classification)
### Download
- [topology](https://s3.us-east-2.amazonaws.com/models.paddlepaddle/03.image_classification/inference_topology.pkl)
- [parameter](https://s3.us-east-2.amazonaws.com/models.paddlepaddle/03.image_classification/param.tar)

### Usage
This is a VGG image classification model trained by [cifar10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html). The cifar10 dataset includes ten classes of 32*32 color images which contain different objects:

| Class | Label |
| :------:| :------:|
| airplane | 0 |
| automobile | 1 |
| bird | 2 |
| cat | 3 |
| deer | 4 |
| dog | 5 |
| frog | 6 |
| horse | 7 |
| ship | 8 |
| truck | 9 |

This model takes an array with 3072 elements as input. So we shall flatten the image before it is sent to the model. The first 1024(32*32) entries contain the red channel values, the next 1024 the green, and the final 1024 the blue. The image is stored in row-major order, so that the first 32 entries of the array are the red channel values of the first row of the image. **All values need to be normalized into the interval of [0, 1], that is to say, divide the original pixel values with 255.** 

The model's response the possibilities of the image belonging to each class.

### Integrate With The Inference Server
1. Download the topology and parameter files through the links above, and copy them to the current directory.

2. Run the following command to start the server (you can stop and remove the server by command `docker rm -f paddle_serve`)
    ```bash
    nvidia-docker run --name 03_serve -v `pwd`:/data -d -p 8000:80 -e WITH_GPU=1 paddlepaddle/book:serve
    ```
    The `03_serve` is the name of the lanched docker, you can use any other name you like as long as there's no conflict with running ones.

3. Test the server is up and running
    ```bash
    docker logs 03_serve
    ```
    If you see the message like this without any error logs:
    ```
    I0915 19:56:44.282585    66 Util.cpp:166] commandline:  --use_gpu=True
    ```
    the service is running well.

4. Use the server
    You need to flatten the image by yourself. Then send them to the server:
    ```bash
    curl -v -H "Content-Type: application/json" -X POST -d '{"image":[0.1,/*...your image data...*/,0.23]}' http://localhost:8000/
    ```
    The `[0.1,/*...your image data...*/,0.23]` is the flattened image, which shall contain 3072 elemnts. And then you will get the response:
    ```
    {
      "code": 0,
      "data": [
        [
          4.751561937155202e-05,
          3.0828364288026933e-06,
          1.4101417946221773e-05,
          0.9994580149650574,
          0.0001739991275826469,
          0.00024292869784403592,
          3.745338835869916e-05,
          1.409481956216041e-05,
          2.895288162108045e-06,
          5.973368843115168e-06
        ]
      ],
      "message": "success"
    }
    ```
    You can find out that the infernce result is 'car' (label 3).

## Sentiment Classification
### Introduction
model for [sentiment classification](https://github.com/PaddlePaddle/book/tree/develop/06.understand_sentiment)

### Download
- [topology](https://s3.us-east-2.amazonaws.com/models.paddlepaddle/06.understand_sentiment/inference_topology.pkl)
- [parameter](https://s3.us-east-2.amazonaws.com/models.paddlepaddle/06.understand_sentiment/param.tar)
- [word dictionary](https://s3.us-east-2.amazonaws.com/models.paddlepaddle/06.understand_sentiment/word_dict.tar)

### Usage
This is a CNN classification model, trained by the [IMDB dataset](http://ai.stanford.edu/~amaas/data/sentiment/).

To do inference, this model takes a sequence of word indexes as input and then outputs possibilities of the sentiment being positive or negative.

For example, we have a sentence:
```
I like it.
```
There are three words in this sentence. By looking up the word dictionary provided above, we get their word index respectively: 8, 37, 7.

```
i --> 8
like --> 37
it --> 7
```
Then we put the sequence `[8, 37, 7]` into the model, and the model will response:

```
0.9999890327453613,
1.0963042768707965e-05
```

The first number is the possibility of this sentence sentiment is positive, and the second one is the possibility of being negative. Obviously, this sentence shows positive sentiment.

### Integrate With The Inference Server
1. Download the topology and parameter files through the links above, and copy them to the current directory.

2. Run the following command to start the server (you can stop and remove the server by command `docker rm -f paddle_serve`)
    ```bash
    docker run --name 06_serve -v `pwd`:/data -d -p 8000:80 -e WITH_GPU=0 paddlepaddle/book:serve
    ```
    The `06_serve` is the name of the lanched docker, you can use any other name you like as long as there's no conflict with running ones.

3. Test the server is up and running
    ```bash
    docker logs 06_serve
    ```
    If you see the message like this without any error logs:
    ```
    I0915 19:56:44.282585    66 Util.cpp:166] commandline:  --use_gpu=False
    ```
    the service is running well.

4. Use the server
    You need to convert words to their indexes by yourself. Then you can send them to the server:
    ```bash
    curl -v -H "Content-Type: application/json" -X POST -d '{"word":[8,37,7]}' http://localhost:8000/
    ```
    The `8,37,7` are indexes of `i like it`. And then you will get the response:
    ```
    {
      "code": 0,
      "data": [
        [
          0.9999890327453613,
          1.0963042768707965e-05
        ]
      ],
      "message": "success"
    }
    ```
    You can find the inference result from field `data`.

## Machine Translation
model for [machine translation](https://github.com/PaddlePaddle/book/tree/develop/08.machine_translation)
- [topology](https://s3.us-east-2.amazonaws.com/models.paddlepaddle/08.machine_translation/inference_topology.pkl)
- [parameter](https://s3.us-east-2.amazonaws.com/models.paddlepaddle/08.machine_translation/param.tar)
- [source dictionary](https://s3.us-east-2.amazonaws.com/models.paddlepaddle/08.machine_translation/src_dict.txt)
- [target dictionary](https://s3.us-east-2.amazonaws.com/models.paddlepaddle/08.machine_translation/trg_dict.txt)

The provided model is trained on the WMT-14 dataset (French to English) and got a BLUE score of 26.92, both the source and target dictionaries have 30000 words.

To use the model directly, one can deploy a Docker-based server locally, that's slow but usable. 

1. Download the file listed above; you can use `wget <url>` to get them local.
2. Run the following command to start a server
```
docker run --name xxx_serve -v $(pwd):/data -d -p 8000:80 -e WITH_GPU=0 paddlepaddle/book:serve
```
that will start a server called `xxx_serve` and it will start a service listening on port `8000`, change a port if the port conflicts.

3. This Machine Translation model can translate a sentence in French to English one, so

   1.  Get a French sentence, transform it into a list of word indices according to the source dictionary.
   1.     For example, "le temps est très bon" will be transformed to `[12, 169, 22, 631]`
   1.     Send request to server, let's take a Python code snippet for example

```python
import requests
r = requests.post("http://127.0.0.1:8000/",
                               json={'source_language_word': [12, 169, 22, 631 ]})

response = eval(r.text)
beam_result = response['data']
```
    
   1. Parse the result of the beam search, reference [req.py](https://gist.github.com/Superjom/04cf4be0178cee3672ee45b02b6c6437) for details.


## Recognize Digits
if you are in a hurry, you can check out the demo code in [RecognizeDigits](https://github.com/dzhwinter/MITHackthonRecognizeDigitsDemo)

Our pretrained model for [Recognize Digits](https://github.com/PaddlePaddle/book/tree/develop/02.recognize_digits)
- [Topology](https://s3.us-east-2.amazonaws.com/models.paddlepaddle/inference_topology.pkl)
- [Parameter](https://s3.us-east-2.amazonaws.com/models.paddlepaddle/param.tar)

The model is trained by [mnist](http://yann.lecun.com/exdb/mnist/) dataset. 

- Input

Input image is handwritten digits gray image, its size should be resized or cropped as 28x28 pixels.

- Output

The inference service will tell the number in the image.

- Inference Service Setup

You can use docker command to set up a fresh inference service for yourself through
```shell
wget https://s3.us-east-2.amazonaws.com/models.paddlepaddle/02.recognize_digits/param.tar
wget https://s3.us-east-2.amazonaws.com/models.paddlepaddle/02.recognize_digits/inference_topology.pkl
nvidia-docker run --name recog_digits_serv -d -v $PWD:/data -p 8100:80 -e WITH_GPU=1 paddlepaddle/book:serve
```
It will download the model necessary files, namely, inference topology and parameters. Then start a docker daemon for inference service. The service API is "http://localhost:8100".
If you want to test if service is started success through [curl](https://github.com/curl/curl), you can paste this command into terminal
```shell
curl -v -H "Content-Type: application/json" -X POST -d '{"img":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]} http://localhost:8100/'
```
Then you will get response of 
```
{
"code": 0,
"data": [
[
0.03862910717725754,
0.5247572064399719,
0.04542972892522812,
0.02226484753191471,
0.09190762042999268,
0.01627335511147976,
0.04605291783809662,
0.13657279312610626,
0.04367228224873543,
0.03444007411599159
]

],
"message": "success"

}
```
If you want to build a real application server. The request format is
``` shell
{
"img": image_flatten_to_list
}
```

## Object Detection

![alt](https://github.com/reyoung/MITHackthonDetectionDemo/raw/master/result.jpg)

If you hurry, check out the [demo code here](https://github.com/reyoung/MITHackthonDetectionDemo).

Here are the model files for `Object Detection`.

* [param.tar](https://s3.us-east-2.amazonaws.com/models.paddlepaddle/SSD/param.tar)
* [inference_topology.pkl](https://s3.us-east-2.amazonaws.com/models.paddlepaddle/SSD/inference_topology.pkl)

That model is trained by `PASCAL VOC` dataset([1](http://host.robots.ox.ac.uk/pascal/VOC/voc2007/index.html), [2](http://host.robots.ox.ac.uk/pascal/VOC/voc2012/index.html)).

The mean pixels of RGB channels are `[104, 117, 124]`. The input image should be resized or cropped as `300 x 300` pixels. 

The labels of detection are:

| class | label |
| --- | --- |
|background | 0 |
| aeroplane | 1 |
| bicycle | 2 |
| bird | 3 |
| boat | 4 |
| bottle | 5 |
| bus | 6 |
| car | 7 |
| cat | 8 |
| chair | 9 |
| cow | 10 |
| diningtable | 11 |
| dog | 12 |
| horse | 13 |
| motorbike| 14 |
| person | 15 |
| pottedplant| 16 |
| sheep | 17 |
| sofa | 18 |
| train | 19 |
| tvmonitor | 20 |


To start a inference server, the `nvidia-docker` must be used. The commands are

```bash
#!/bin/bash
wget https://s3.us-east-2.amazonaws.com/models.paddlepaddle/SSD/param.tar
wget https://s3.us-east-2.amazonaws.com/models.paddlepaddle/SSD/inference_topology.pkl
nvidia-docker run --name detection_serv -d -v $PWD:/data -p 9000:80 -e WITH_GPU=1 paddlepaddle/book:serve
```

It will start a restful HTTP service on `0.0.0.0:9000`. The api uri is `/`. 

The request is a json object, which looks like

```json
{
  "image": [ -104, 108, 112, ...]
}
```

The `image` field is a `300 x 300` images which is flatten in one dimemsion array. The pixels of each channel is minused by mean values, i.e., `[104, 117, 124]`.

The sample program are 

```python
import numpy as np
import requests
from PIL import Image
import json

# Change to your backend URL
BACKEND_URL = "http://127.0.0.1:9000"

img = Image.open("test.jpg")
# Resize or crop to 300 x 300
img = img.crop((0, 0, 300, 300))
mean = np.array([104, 117, 124], dtype='float32')[:, np.newaxis, np.newaxis]

# The image shape should be [channel, height, width], i.e., [3, 300, 300]
img = np.swapaxes(img, 1, 2)
img = np.swapaxes(img, 1, 0)

img = (np.array(img) - mean).flatten()
req = {"image": img.tolist()}


req = requests.request("POST", url=BACKEND_URL, json=req)
print json.dumps(req.json())
```

The response json should be like this

```json
{
    "message": "success",
    "code": 0,
    "data": [
        [
            0,
            3,
            0.013827803544700146,
            0.914117693901062,
            0.6044294238090515,
            1,
            0.7246007323265076
        ],
        [ ... ],
        ...
    ]
}
```

The response contains `message` and `code` for status. The `data` is a array of `7 dimension array`. Each 7 dimension array should be

```text
0 -- instance num, always be zero
3 -- detection label. 3 means the `3+1` of the labels, i.e., bird
0.0138 -- confidence score. Higher is better.
0.914 -- x (image width) min position. i.e. 300 * 0.914 pixel
0.604 -- y (image height) mix position. i.e. 300 * 0.614 pixel
1 -- x (image width) max position. i.e. 300 * 1 pixel
0.724 -- y (image height) max position. i.e. 300 * 0.724 pixel
```

You can find the sample [demo code here](https://github.com/reyoung/MITHackthonDetectionDemo).

### Integrate With The Inference Server

1. Download the topology and parameter files from the links above, and copy them to the current directory.
1. Run the following command to start the server (you can stop the server by command `docker rm -f paddle_serve`)
    ```bash
    docker run --name paddle_serve -v `pwd`:/data -d -p 8000:80 -e WITH_GPU=0 paddlepaddle/book:serve
    ```
1. Test the server is up and running
    ```bash
    curl -v -H "Content-Type: application/json" -X POST -d '{"img":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]}' http://localhost:8000/
    ```

1. Test the server with Python
https://github.com/PaddlePaddle/book/blob/develop/02.recognize_digits/client/client.py