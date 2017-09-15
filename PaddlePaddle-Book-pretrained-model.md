## How to use model
for how to use model for inference, please refer [here](https://github.com/PaddlePaddle/book/blob/develop/mnist-client/README.md)

## word2vec
model for [word2vec](https://github.com/PaddlePaddle/book/tree/develop/04.word2vec)
- [topology](https://s3.us-east-2.amazonaws.com/models.paddlepaddle/04.word2vec/inference_topology.pkl)
- [parameter](https://s3.us-east-2.amazonaws.com/models.paddlepaddle/04.word2vec/param.tar)
- [word dict](https://s3.us-east-2.amazonaws.com/models.paddlepaddle/04.word2vec/word_dict)

## Image Classification
model for [image classification](https://github.com/PaddlePaddle/book/tree/develop/03.image_classification)
- [topology](https://s3.us-east-2.amazonaws.com/models.paddlepaddle/03.image_classification/inference_topology.pkl)
- [parameter](https://s3.us-east-2.amazonaws.com/models.paddlepaddle/03.image_classification/param.tar)

## Understand Sentiment
model for [understand sentiment](https://github.com/PaddlePaddle/book/tree/develop/06.understand_sentiment)
- [topology](https://s3.us-east-2.amazonaws.com/models.paddlepaddle/06.understand_sentiment/inference_topology.pkl)
- [parameter](https://s3.us-east-2.amazonaws.com/models.paddlepaddle/06.understand_sentiment/param.tar)
- [word dictionary](https://s3.us-east-2.amazonaws.com/models.paddlepaddle/06.understand_sentiment/word_dict.tar)

## Machine Translation
model for [machine translation](https://github.com/PaddlePaddle/book/tree/develop/08.machine_translation)
- [topology](https://s3.us-east-2.amazonaws.com/models.paddlepaddle/08.machine_translation/inference_topology.pkl)
- [parameter](https://s3.us-east-2.amazonaws.com/models.paddlepaddle/08.machine_translation/param.tar)
- [source dictionary](https://s3.us-east-2.amazonaws.com/models.paddlepaddle/08.machine_translation/src_dict.txt)
- [target dictionary](https://s3.us-east-2.amazonaws.com/models.paddlepaddle/08.machine_translation/trg_dict.txt)

## Recognize Digits

Model for [Recognize Digits](https://github.com/PaddlePaddle/book/tree/develop/02.recognize_digits)
- [Topology](https://s3.us-east-2.amazonaws.com/models.paddlepaddle/inference_topology.pkl)
- [Parameter](https://s3.us-east-2.amazonaws.com/models.paddlepaddle/param.tar)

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