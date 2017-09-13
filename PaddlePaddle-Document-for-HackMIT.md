## PaddlePaddle Introduction

## How to Use Docker
[TLDR for new docker user](https://github.com/PaddlePaddle/Paddle/wiki/TLDR-for-new-docker-user)

## How to use GPU resource on AWS

For general instructions on using connecting EC2 instance, please refer to AWS's [detailed guide](http://docs.aws.amazon.com/AWSEC2/latest/UserGuide/AccessingInstancesLinux.html).

`mkdir -p ~/.ssh`
Move the downloaded .pem file to the .ssh directory we just created:
 `mv ~/Downloads/hackmit-paddlepaddle-1.pem ~/.ssh`
Change the permissions of the .pem file so only the root user can read it:
 `chmod 400 ~/.ssh/hackmit-paddlepaddle-1.pem`
Use the ssh command with your public DNS hostname to connect to your instance `ssh -i hackmit-paddlepaddle-1.pem ubuntu@10.254.142.33`

1. On your local machine, open up the Terminal application, or other command-line shell applications, navigate to the directory of the private key file `hackmit-paddlepaddle-1.pem` provided (please contact me for your copy).

2. Change the permissions of the .pem file so only the root user can read it:
 `chmod 400 hackmit-paddlepaddle-1.pem`

or other filenames using
`chmod 400 $filename`. 
  

3. Use the ssh command to connect to the instance with the ip address provided. For example, if the ip address is `10.254.142.33`,

    `ssh -i hackmit-paddlepaddle-1.pem ubuntu@10.254.142.33`


## Pretrained-Models

## End-to-End Mnist Demo
The code and the documentation for this portion lives on https://github.com/PaddlePaddle/book/blob/develop/mnist-client/README.md

## PaddlePaddle Inference Server Example

https://github.com/PaddlePaddle/book/blob/develop/serve/README.md