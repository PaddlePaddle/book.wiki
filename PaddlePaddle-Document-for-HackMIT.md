## PaddlePaddle Introduction

## How to Use Docker
[TLDR for new docker user](https://github.com/PaddlePaddle/Paddle/wiki/TLDR-for-new-docker-user)

## how to train model with Paddle Book Docker Image
1. pull and run the docker image
```shell
# for CPU-only
docker run -it -v $HOME/.cache:/root/.cache --name xxx paddlepaddle/book:latest /bin/bash
# for GPU support
nvidia-docker run -it -v $HOME/.cache:/root/.cache --name xxx paddlepaddle/book:latest-gpu /bin/bash
```

2. After step 1, you are expected to see 
![image](https://user-images.githubusercontent.com/3048612/30405546-52e953b6-98a1-11e7-9f4e-f0d95ed9172b.png)

3. Navigate to the book chapter directory, such as `02.recognize_digits`
```shell
cd /book/02.recognize_digits/
```

4. Run training process.
```shell
python train.py
```

## How to use GPU resource on AWS

For general instructions on using connecting EC2 instance, please refer to AWS's [detailed guide](http://docs.aws.amazon.com/AWSEC2/latest/UserGuide/AccessingInstancesLinux.html).

1. On your *local* machine, open up the Terminal application, or other command-line shell applications, navigate to the directory of the private key file `hackmit-paddlepaddle-1.pem` provided (please contact me for your copy).

2. Change the permissions of the .pem file so only the root user can read it:
 `chmod 400 hackmit-paddlepaddle-1.pem`

    or other filenames using
    `chmod 400 $filename`. 
  

3. Use the ssh command to connect to the instance with the IP address provided. For example, if the IP address is `10.254.142.33`,

    `ssh -i hackmit-paddlepaddle-1.pem ubuntu@10.254.142.33`


## Pretrained-Models
https://github.com/PaddlePaddle/book/wiki/PaddlePaddle-Book-pretrained-model

## End-to-End Mnist Demo
The code and the documentation for this portion lives [here](https://github.com/PaddlePaddle/book/tree/develop/mnist-client).

## PaddlePaddle Inference Server Example

https://github.com/PaddlePaddle/book/tree/develop/serve