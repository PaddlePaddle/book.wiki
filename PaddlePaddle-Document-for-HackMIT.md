## PaddlePaddle Introduction

## How to Use Docker
[TLDR for new docker user](https://github.com/PaddlePaddle/Paddle/wiki/TLDR-for-new-docker-user)

## How to use GPU resource on AWS

For general instructions using connecting EC2 instance, Please refer to http://docs.aws.amazon.com/AWSEC2/latest/UserGuide/AccessingInstancesLinux.html for more details.

1. In a command-line shell, change directories to the location of the private key file (hackmit-paddlepaddle-1.pem) provided.

2. Use the chmod command to make sure that your private key file isn't publicly viewable. For example, if the name of your private key file hackmit-paddlepaddle-1.pem, use the following command:

    chmod 400 hackmit-paddlepaddle-1.pem

3. Use the ssh command to connect to the instance with the ip address provided. For example, if the ip address is 10.254.142.33,

    ssh -i hackmit-paddlepaddle-1.pem ubuntu@10.254.142.33


## Pretrained-Models

## End-to-End Mnist Demo
The code and the documentation for this portion lives on https://github.com/PaddlePaddle/book/tree/develop/serve