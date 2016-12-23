Github Flavored Markdown语法存在以下问题：

- 表格是无法居中的。
- 图片居中方法：不要用markdown的图片语法，但可以用css。
```bash
<p align="center">
<img src="image/your_image.png"><br/>
图1. image_name
</p>
```
- latex公式渲染方法：采用chrome插件[GitHub with MathJax](https://chrome.google.com/webstore/detail/github-with-mathjax/ioemnmodlmafdkllaclgeombjnmnbima)。PS: 现在markdown里的latex公式是无法在github显示的，但之后所有markdown格式都要转为ipynb格式，而ipynb对latex支持很好，所以我们先只装插件，做到能看。