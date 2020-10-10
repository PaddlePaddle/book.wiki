## 1、Fork仓库

跳转到[PaddlePaddle/book](https://github.com/Paddle/book)页面，然后点击右上角的`Fork`按钮，将会生成一个在自己目录下的Github仓库，`https://github.com/YOUR USERNAME/book`。

## 2、克隆仓库到本地

```shell
$ git clone https://github.com/YOUR USERNAME/book
$ cd book
```

## 3、添加远程同步仓库

本步骤主要是用于后续将主库`PaddlePaddle/Paddle`中已发生的更新同步到自己的仓库中。

1）首先，我们先进入到我们的本地仓库目录

```shell
$ cd book
$ git remote add upstream https://github.com/PaddlePaddle/book
$ git remote -v
origin	https://github.com/YOUR USERNAME/book.git (fetch)
origin	https://github.com/YOUR USERNAME/book.git (push)
upstream	https://github.com/PaddlePaddle/book.git (fetch)
upstream	https://github.com/PaddlePaddle/book.git (push)
```