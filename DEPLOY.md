# GitHub Pages 部署指南

## 前置准备

确保你已安装：
- Git（已安装 ✅）
- GitHub 账号（用户名：xiulizhang123）

---

## 步骤一：在 GitHub 创建仓库

1. 打开浏览器，访问 https://github.com/new
2. 填写信息：
   - Repository name: `ai-identification-website`
   - Description: `AI智能识别系统网站`
   - 选择 **Public**（公开）
   - ❌ 不要勾选 "Add a README file"
   - ❌ 不要勾选 "Add .gitignore"
   - ❌ 不要选择 License
3. 点击 **Create repository** 按钮

---

## 步骤二：在终端执行以下命令

打开终端（Terminal），**复制粘贴**以下所有命令：

```bash
# 进入项目目录
cd /Users/zhangxiuli/.qclaw/workspace/ai-identification-website

# 添加远程仓库
git remote add origin https://github.com/xiulizhang123/ai-identification-website.git

# 重命名分支为 main
git branch -M main

# 推送代码到 GitHub
git push -u origin main
```

**注意：** 第一次推送时会弹出 GitHub 登录窗口，按提示登录即可。

---

## 步骤三：开启 GitHub Pages

1. 打开浏览器，访问：https://github.com/xiulizhang123/ai-identification-website
2. 点击 **Settings**（设置）选项卡
3. 在左侧菜单找到 **Pages**
4. 在 **Source** 部分：
   - Branch 选择 **main**
   - 文件夹选择 **/ (root)**
5. 点击 **Save**

---

## 步骤四：访问你的网站

等待 1-3 分钟后，你的网站就会上线：

🌐 **https://xiulizhang123.github.io/ai-identification-website/**

---

## 常见问题

### Q: 推送时提示 Permission denied
A: 需要先登录 GitHub。在终端执行：
```bash
git config --global user.email "xiulizhang227@gmail.com"
git config --global user.name "xiulizhang123"
```

### Q: 网站显示 404
A: GitHub Pages 需要几分钟生效，请稍后再试。

### Q: 如何更新网站？
A: 修改本地文件后，在终端执行：
```bash
cd /Users/zhangxiuli/.qclaw/workspace/ai-identification-website
git add .
git commit -m "更新网站"
git push
```

---

## 绑定自定义域名（可选）

如果你有自己的域名（如 hopeai.hk），可以在 GitHub Pages 设置中绑定：

1. 在仓库 Settings → Pages → Custom domain 填入你的域名
2. 在域名服务商处添加 CNAME 记录指向 `xiulizhang123.github.io`
3. 等待 DNS 生效

---

**完成后，你就拥有一个正式的在线网站了！** 🎉
