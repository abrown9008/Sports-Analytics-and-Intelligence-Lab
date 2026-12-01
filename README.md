<p align="center">
  <img src="images/logo/Stacked lockup@1x.png" alt="Sports Analytics and Intelligence Lab (SAIL) logo" width="500">
</p>

<h3 align="center">Kennesaw State University</h3>

<p align="center">
  <strong>PI: Dr. Austin R. Brown</strong>
</p>

<p align="center">
  <em>Turning sports data into smarter decisions.</em>
</p>

The **Sports Analytics and Intelligence Lab (SAIL)** at Kennesaw State University brings together students and faculty to apply **statistics, data science, artificial intelligence, and decision science** to real-world problems in sports.

SAIL is both a **research laboratory and a product-development environment**. We work with sports organizations to develop analytical methods, decision-support tools, and intelligent systems that can improve athlete health, performance, and decision-making.

---

## 🔬 What We Do

SAIL focuses on four interconnected areas:

* **Athlete Health & Performance** — injury and reinjury, workload, recovery, and player development
* **Sports Analytics** — statistical modeling, machine learning, performance analysis, and forecasting
* **Sports Intelligence** — decision support, uncertainty quantification, and human-AI collaboration
* **Applied AI** — generative AI, intelligent systems, and natural-language interfaces for sports data

Our philosophy is simple:

> **The goal isn't to replace human decision-makers with algorithms. It's to give people better information with which to make better decisions.**

---

---

## 🧭 The Crew

### Faculty

<table>
  <tr>
    <td width="160" valign="top">
      <img src="images/people/austin.jpg" width="140" alt="Dr. Austin R. Brown">
    </td>
    <td valign="top">
      <b>Dr. Austin R. Brown</b> — <i>Principal Investigator</i><br>
      "My research spans sports medicine and epidemiology, sports analytics, and educational research. The common thread is process evaluation and improvement. Whether monitoring an athlete’s return from injury or assessing a course redesign, I apply tools from statistical process monitoring to identify when something has meaningfully changed and why it matters."
    </td>
  </tr>
</table>

### Current Students

<table>
  <tr>
    <td width="160" valign="top">
      <img src="images/people/faruk.jpg" width="140" alt="Student Name"><br>
    </td>
    <td valign="top">
      <b>Faruk Muritala</b> - <i>Ph.D. Graduate Research Assistant</i><br>
      Faruk developed the CSB-EWMA chart, a nonparametric control-chart method for monitoring multiple binary data streams. Functionality for this package is maintained through the
      <a href="https://cran.r-project.org/web/packages/csbewma/index.html">csbewma</a>
      R package on CRAN. He has also applied control-charting methods to sports injury risk, including the lab’s MLB pitcher reinjury and NBA subsequent-injury work.
    </td>
  </tr>
</table>

<table>
  <tr>
    <td width="160" valign="top">
      <img src="images/people/Chad_Bishop_profile _picture.jpg" width="140" alt="Student Name"><br>
    </td>
    <td valign="top">
      <b>Chad Bishop</b> - <i>Ph.D. Graduate Research Assistant</i><br>
      "My background is in mechanical engineering and performance testing, and my research interests include statistical process monitoring, machine learning, and predictive modeling. I am particularly interested in developing statistical methods to detect meaningful changes in complex systems, whether monitoring the performance of mechanical systems or evaluating an athlete's performance and risk of injury."
    </td>
  </tr>
</table>


<table>
  <tr>
    <td width="160" valign="top">
      <img src="images/people/jafaar.jpg" width="140" alt="Student Name"><br>
    </td>
    <td valign="top">
      <b>Jafaar Olasunkanmi Lawal</b> - <i>Ph.D. Graduate Research Assistant</i><br>
       "I am enthusiastic about the intersection of statistics and natural language processing. I hope to contribute to sentiment analysis by combining statistical methods with modern text mining techniques. I am eager to learn and grow as a researcher in this space, and I am also excited to be here."
    </td>
  </tr>
</table>

<table>
  <tr>
    <td width="160" valign="top">
      <img src="images/people/nathan.jpg" width="140" alt="Student Name"><br>
    </td>
    <td valign="top">
      <b>Nathan Gruwell</b> - <i>M.S. Graduate Research Assistant</i><br>
       "I am super excited to work on a project containing sport-related injuries, as it was what took me out of my own sport. Being able to create real solutions to prevent these kinds of injuries through the use of statistical methods is something I am passionate about."
    </td>
  </tr>
</table>

## 🏟️ Research & Projects

SAIL's work spans methodological research, applied analytics, and real-world product development.

### Athlete Health & Injury

**Early Identification of Subsequent Injury Risk Among National Basketball Association Players Using a Quality Monitoring Technique**  
A statistical process monitoring framework combining EWMA and CUSUM methods with individualized performance baselines to identify meaningful changes in player performance following injury.

[Basketball Studies (2026)](https://doi.org/10.1016/j.basket.2026.100011)

**A Quality Monitoring Approach to Evaluating Reinjury Likelihood to Major League Baseball Pitchers**  
A statistical process monitoring framework combining process capability and CUSUM methods to identify deterioration in pitcher performance following injury.

[Research in Sports Medicine (2026)](https://doi.org/10.1080/15438627.2026.2632610)

**Predicting Multiple Injuries to Major League Baseball Pitchers**  
A logistic regression analysis examining factors associated with multiple injury events among MLB pitchers.

[Research in Sports Medicine (2023)](https://doi.org/10.1080/15438627.2022.2052067)

### Process Monitoring Technique Development

**A Nonparametric Adaptive EWMA Control Chart for Binary Monitoring of Multiple Stream Processes**  
*Faruk Muritala's Dissertation Topic*  
A new EWMA control chart for monitoring binary outcomes across multiple independent streams. It uses the exact time-varying variance to give accurate control limits from the very first sample, and it detects moderate shifts within a few samples across a range of data distributions. Multiple-stream binary data are common in sports, such as success/failure outcomes tracked across many players or teams at once.

[arXiv Preprint (2026)](https://arxiv.org/abs/2604.12095)  
[R Package `csbewma` (2026)](https://cran.r-project.org/web/packages/csbewma/index.html)

**A Nonparametric CUSUM Control Chart for Multiple Stream Processes based on a Modified Extended Median Test**  
A distribution-free CUSUM chart for monitoring several identical processes at once, built on a modified extended median test. Simulations show it performs consistently with both normal and non-normal data and can outperform traditional parametric charts when normality can’t be assumed -- also a useful characteristic when monitoring sports performance data which can be highly skewed.

[Communications in Statistics - Theory and Methods (2020)](https://doi.org/10.1080/03610926.2020.1738492)  
[R Package `nemtr` (2023)](https://cran.r-project.org/web/packages/nemtr/index.html)

**The Alternative Distribution of the Nonparametric Extended Median Test CUSUM chart for Multiple Stream Processes**  
Derives the alternative distribution of the NEMT-CUSUM plotting statistic so practitioners can estimate statistical power, the probability of detecting a shift in a subset of streams at a given point in time. This helps chart operators judge how effective the chart will be before a monitoring program begins.

[Communications in Statistics - Theory and Methods (2020)](https://doi.org/10.1080/03610926.2020.1850792)  

### Emerging Projects

SAIL is expanding this work into:

* Athlete workload and performance monitoring
* Coaching and decision intelligence
* Recruiting and transfer portal analytics
* Sports AI and intelligent systems
* Statistical process monitoring for sports
* AI-assisted analysis of sports data

---

## 🎓 Student Research

SAIL is built around **faculty-mentored student research and development**.

Undergraduate, master's, and doctoral students work on authentic problems using real sports data. Projects may result in:

**Research → Prototypes → Publications → Products**

Students gain experience in statistical modeling, programming, data engineering, AI, visualization, research communication, and collaborative product development.

---

## 🤝 Collaborate With Us

SAIL welcomes collaboration with:

* Collegiate and professional sports organizations
* Coaches and performance staff
* Sports technology companies
* Healthcare and human-performance organizations
* Researchers and academic institutions
* Industry partners

Have a sports problem you'd like to investigate?

**Let's turn it into a research question.**

---

## ⚓ SAIL

**Research. Intelligence. Innovation. Impact.**

*Kennesaw State University*



