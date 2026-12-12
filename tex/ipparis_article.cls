%% ipparis_article.cls -- IP Paris article class
\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{ipparis_article}[2026/12/04 IP Paris article class]
%
% ---------- Class options ----------
% [fleqn] left-aligns displayed equations; amsmath picks it up as a global option.
\DeclareOption{fleqn}{}
% [final] suppresses the overfull-box rule; [draft] (default) shows it.
\DeclareOption{final}{\setlength{\overfullrule}{0pt}}
\DeclareOption{draft}{}
\DeclareOption*{\ClassWarning{ipparis_article}{Unknown class option `\CurrentOption'}}
\ExecuteOptions{draft}
\ProcessOptions\relax
\@twosidetrue\@mparswitchtrue\@twocolumnfalse
%
\newcommand\bibname{REFERENCES}
\newcommand\figurename{Fig.}
\newcommand\tablename{Table}
\newcommand\appendixname{Appendix}
%
\newdimen\trimwidth
%
\newdimen\tempdimen
\newskip\normalbaselineskip
%
\newdimen\enumdim
\newskip\tableleftskip
\newskip\tablerightskip
\newskip\tabnoteleftskip
\newskip\tabnoterightskip
%
\newdimen\mathindent
%
\newbox\tempbox
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% End Boxes & Dimensions %%%%%%%%%%%%%%%%%
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% Fonts %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
% Font setup
\RequirePackage{iftex}
\ifPDFTeX
  % --- pdfLaTeX ---
  % Proper glyph encoding + Times/Helvetica-like look.
  \RequirePackage[T1]{fontenc}
  \RequirePackage[utf8]{inputenc}
  \RequirePackage{textcomp}
  % Text/math fonts (Times-like)
  \RequirePackage{newtxtext}
  \RequirePackage{newtxmath}
  % Sans/mono
  \RequirePackage[scaled=0.92]{helvet}
  \RequirePackage{courier}
\else
  % --- LuaLaTeX / XeLaTeX ---
  % Avoid TU/phv font-shape errors by using fontspec fonts with TU encoding.
  \RequirePackage{fontspec}
  \defaultfontfeatures{Ligatures=TeX}
  \setmainfont{TeX Gyre Termes}
  \setsansfont{TeX Gyre Heros}[Scale=0.92]
  \setmonofont{TeX Gyre Cursor}
  \RequirePackage{unicode-math}
  \setmathfont{TeX Gyre Termes Math}
  \AtBeginDocument{%
  \renewcommand{\mathbf}[1]{\symbf{#1}}%
  \renewcommand{\mathrm}[1]{\symrm{#1}}%
}
\fi
% headings
\def\rhfont{\fontfamily{\sfdefault}\fontsize{7}{8}\selectfont}
\def\foliofont{\fontfamily{\sfdefault}\fontsize{7}{8}\selectfont\bfseries}
\def\titlefont{\fontfamily{\sfdefault}\fontsize{20}{24}\leftskip0pt plus1fill\rightskip\leftskip\selectfont\bfseries}
\def\authorfont{\reset@font\fontfamily{\sfdefault}\fontsize{10}{10}\selectfont\bfseries\centering}
\def\authoremailfont{\reset@font\fontsize{8}{8}\selectfont}%
\def\abstractfont{\fontsize{9}{10}\leftskip6.25pc\rightskip\leftskip\selectfont}
\def\keywordsfont{\rightskip0pt plus1fill}
%% section
\def\sectionfont{\fontfamily{\sfdefault}\fontsize{10}{12}\rightskip0pc plus1fill\selectfont\bfseries}
\def\subsectionfont{\fontfamily{\sfdefault}\fontsize{10}{12}\rightskip0pc plus1fill\selectfont\bfseries}
\def\subsubsectionfont{\fontfamily{\sfdefault}\fontsize{10}{12}\rightskip0pc plus1fill\selectfont\bfseries\itshape}
\def\paragraphfont{\itshape}%
\def\subparagraphfont{}%
%% figure
\def\figcaptionfont{\fontsize{9}{10}\selectfont}
\def\figcaptionnumfont{\fontsize{9}{10}\selectfont}
\def\tablecaptionfont{\fontsize{9}{10}\selectfont\leftskip\tableleftskip\rightskip\tablerightskip}%
\def\tablecaptionnumfont{\fontsize{9}{10}\selectfont}%
\def\tabnotefont{\fontsize{8}{9}\selectfont\leftskip\tabnoteleftskip\rightskip\tabnoterightskip}%
%% BM
\def\bibliofont{\fontsize{10}{12}\selectfont}
%
\def\listfont{}
%
%%%%%%%%%%%%%%%%%%%%%%%%% Fonts %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
%
\normalbaselineskip12pt
%
% Define \normalsize locally (this is a standalone class, not based on article.cls)
% so \normalsize may not exist yet.
\def\normalsize{%
   \@setfontsize\normalsize\@xpt{12}
   \abovedisplayskip 5.5\p@ \@plus2\p@ \@minus.5\p@
   \abovedisplayshortskip \abovedisplayskip
   \belowdisplayshortskip \abovedisplayskip
   \belowdisplayskip \abovedisplayskip
   \let\@listi\@listI}
\normalsize
%
\newcommand\small{%
   \@setfontsize\small\@ixpt{11}%
   \abovedisplayskip 8.5\p@ \@plus3\p@ \@minus4\p@
   \abovedisplayshortskip \z@ \@plus2\p@
   \belowdisplayshortskip 4\p@ \@plus2\p@ \@minus2\p@
   \def\@listi{\leftmargin\leftmargini
               \topsep 4\p@ \@plus2\p@ \@minus2\p@
               \parsep 2\p@ \@plus\p@ \@minus\p@
               \itemsep \parsep}%
   \belowdisplayskip \abovedisplayskip
   \setSmallDelims}
%
\def\setSmallDelims{%
\def\big##1{{\hbox{$\left##1\vbox to7.5\p@{}\right.\n@space$}}}%
\def\Big##1{{\hbox{$\left##1\vbox to10.5\p@{}\right.\n@space$}}}%
\def\bigg##1{{\hbox{$\left##1\vbox to13.5\p@{}\right.\n@space$}}}%
\def\Bigg##1{{\hbox{$\left##1\vbox to16.5\p@{}\right.\n@space$}}}%
}
%
\newcommand\footnotesize{%
   \@setfontsize\footnotesize\@ixpt{11}%
   \abovedisplayskip 6\p@ \@plus2\p@ \@minus4\p@
   \abovedisplayshortskip \z@ \@plus\p@
   \belowdisplayshortskip 3\p@ \@plus\p@ \@minus2\p@
   \def\@listi{\leftmargin\leftmargini
               \topsep 3\p@ \@plus\p@ \@minus\p@
               \parsep 2\p@ \@plus\p@ \@minus\p@
               \itemsep \parsep}%
   \belowdisplayskip \abovedisplayskip
   \setFootnotesizeDelims}
%
\def\setFootnotesizeDelims{%
\def\big##1{{\hbox{$\left##1\vbox to6.5\p@{}\right.\n@space$}}}%
\def\Big##1{{\hbox{$\left##1\vbox to9.5\p@{}\right.\n@space$}}}%
\def\bigg##1{{\hbox{$\left##1\vbox to12.5\p@{}\right.\n@space$}}}%
\def\Bigg##1{{\hbox{$\left##1\vbox to15.5\p@{}\right.\n@space$}}}%
}
%
\newcommand\scriptsize{\@setfontsize\scriptsize\@viipt\@viiipt}
\newcommand\tiny{\@setfontsize\tiny\@vpt\@vipt}
\newcommand\large{\@setfontsize\large\@xiipt{14}}
\newcommand\Large{\@setfontsize\Large\@xivpt{18}}
\newcommand\LARGE{\@setfontsize\LARGE\@xviipt{22}}
\newcommand\huge{\@setfontsize\huge\@xxpt{25}}
\newcommand\Huge{\@setfontsize\Huge\@xxvpt{30}}
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% End Fonts %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% Parameters %%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
\setlength\trimwidth{8.0625in}
\setlength\paperheight {10.875in}%
\setlength\paperwidth  {8.0625in}%
\def\special@paper{8.0625in,10.875in}
\special{papersize=8.0625in,10.875in}
%
\setlength\textheight{59\baselineskip}
\addtolength\textheight{-4.15pt}
\setlength\textwidth{40.5pc}
%
\setlength\topmargin{16.8pt}%{22.5pt}
\setlength\oddsidemargin   {54pt}
\setlength\evensidemargin\trimwidth
\addtolength\evensidemargin{-\textwidth}
\addtolength\evensidemargin{-\oddsidemargin}
%
\setlength\headheight{6\p@}%
\setlength\headsep   {14.6pt}
\setlength\topskip   {7.6\p@}
%
\setlength\footskip{21.5pt}%.35in}
\setlength\maxdepth{4\p@}
%
\setlength\parindent{1em}
%
\setlength\marginparwidth {1pc}%.75in}
\setlength\marginparsep{3\p@}
\setlength\marginparpush{5\p@}
%
\setlength\footnotesep{6.65\p@}
\setlength{\skip\footins}{21\p@ \@plus 8\p@ \@minus 8\p@}% change + based on FN font height
\skip\@mpfootins = \skip\footins
%
\setlength\floatsep    {12\p@ \@plus 2\p@ \@minus 2\p@}
\setlength\textfloatsep{20\p@ \@plus 2\p@ \@minus 4\p@}
\setlength\intextsep   {12\p@ \@plus 2\p@ \@minus 2\p@}
\setlength\dblfloatsep    {12\p@ \@plus 2\p@ \@minus 2\p@}
\setlength\dbltextfloatsep{20\p@ \@plus 2\p@ \@minus 4\p@}
\setlength\@fptop{0\p@}
\setlength\@fpsep{8\p@ \@plus 1fil}
\setlength\@fpbot{0\p@ \@plus 1fil}
\setlength\@dblfptop{0\p@}
\setlength\@dblfpsep{8\p@ \@plus 1fil}
\setlength\@dblfpbot{0\p@ \@plus 1fil}
%
\setlength\partopsep{0pt}
\setlength\lineskip{1\p@}% check if it can be flexible
\setlength\normallineskip{1\p@}%
\renewcommand\baselinestretch{}
\setlength\parskip{\z@}%
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% End Parameters %%%%%%%%%%%%%%%%%%%%%%%%%
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%  Article Title  %%%%%%%%%%%%%%%%%%%%%%%%%%
%
\def\title#1{\gdef\@title{#1}}
\def\authorgroup#1{\long\gdef\@author{\par\noindent{\authorfont#1\par}}}%
\def\author#1{{\authorfont#1}}
\def\email#1{{\vskip1.8pt\authoremailfont#1\par}}
%
\renewcommand\thefootnote{\@fnsymbol\c@footnote}%
\newcommand\maketitle{\clearpage\par%
  \begingroup%
    \twocolumn[\@maketitle]%
    \thispagestyle{plain}%
  \@thanks%
  \endgroup%
  \let\@maketitle\relax
   \gdef\@author{}%
  \gdef\@title{}%
  \gdef\@thanks{}%
  \renewcommand\thefootnote{\arabic{footnote}}%
  \setcounter{footnote}{0}%
  \setcounter{section}{0}%
}
%
\def\@maketitle{%
  \clearpage%
  \null%
  \bgroup%
  \vspace*{8pt}%
    {\ifx\@title\@empty\else\titlefont\@title\vphantom{pg}\fi\par\vspace*{50pt}}%
    \@author\vskip28pt%26pt
    \setlength{\parindent}{1em}
    {\ifx\@abstract\empty\else{\reset@font\abstractfont\@abstract\par}\fi}%
     \vskip50.5pt%
  \egroup}
%
\def\@abstract{}%
\def\abstract#1{\gdef\@abstract{\par#1\par}}%
%
\newenvironment{keywords}{\par\addvspace{11pt}
                \noindent\textbf{Keywords: }\keywordsfont\ignorespaces%
               }{\par\addvspace{0pt}}
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%  Sectioning commands  %%%%%%%%%%%%%%%%%%%%
%
\setcounter{secnumdepth}{4}
\newcounter {section}
\newcounter {subsection}[section]
\newcounter {subsubsection}[subsection]
\newcounter {paragraph}[subsubsection]
\newcounter {subparagraph}[paragraph]
\renewcommand\thesection       {\arabic{section}}
\renewcommand\thesubsection    {\thesection.\arabic{subsection}}
\renewcommand\thesubsubsection {\thesubsection .\arabic{subsubsection}}
\renewcommand\theparagraph     {\thesubsubsection.\arabic{paragraph}}
\renewcommand\thesubparagraph  {\theparagraph.\arabic{subparagraph}}
%
\def\@seccntformat#1{\csname the#1\endcsname\hskip5pt}
%
\newcommand\section{\@startsection {section}{1}{\z@}{16pt \@plus 2pt \@minus .2pt}{8pt}{\sectionfont}}%
\newcommand\subsection{\@startsection{subsection}{2}{\z@}{12pt \@plus 2pt \@minus .2pt}{2pt}{\subsectionfont}}%
\newcommand\subsubsection{\@startsection{subsubsection}{3}{\z@}{12pt \@plus 2pt \@minus .2pt}{2pt}{\subsubsectionfont}}%
\newcommand\paragraph{\@startsection{paragraph}{4}{1em}{-0.0001pt}{-1em}{\paragraphfont}}%
\newcommand\subparagraph{\@startsection{subparagraph}{5}{\parindent}{-19pt \@plus -2pt \@minus -.2pt}{-1em}{\subparagraphfont}}%
%
\def\@sect#1#2#3#4#5#6[#7]#8{%
  \ifnum #2>\c@secnumdepth%
    \let\@svsec\@empty%
  \else%
    \refstepcounter{#1}%
    \let\@@protect\protect
    \def\protect{\noexpand\protect\noexpand}%
    \edef\@svsec{\@seccntformat{#1}}%
    \let\protect\@@protect%
  \fi
  \@tempskipa #5\relax%
  \ifdim \@tempskipa>\z@%
    \begingroup #6\relax%
        \noindent{\hskip #3\relax\@svsec}%
              {\interlinepenalty \@M
              \ifnum#2=1 \MakeUppercase{#8}\else #8\fi
              \par}%
    \endgroup%
  \else%
    \def\@svsechd{#6\hskip #3\relax%
      \@svsec #8\ifnum#2=3\else\ifnum#2=4\fi\fi\csname #1mark\endcsname{#7}%
      \addcontentsline{toc}{#1}{\ifnum #2>\c@secnumdepth \else\protect\numberline{\csname the#1\endcsname}\fi#7}}%
  \fi%
  \@xsect{#5}}%
%
\def\@startsection#1#2#3#4#5#6{%
  \if@noskipsec \leavevmode \fi
  \par
  \@tempskipa #4\relax
  \@afterindenttrue
  \ifdim \@tempskipa <\z@
    \@tempskipa -\@tempskipa \@afterindentfalse
  \fi
  \if@nobreak
    \everypar{}
  \else
    \addpenalty\@secpenalty\addvspace\@tempskipa
  \fi
  \@ifstar
    {\@ssect{#3}{#4}{#5}{#6}}%
    {\@dblarg{\@sect{#1}{#2}{#3}{#4}{#5}{#6}}}}
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%  End Sectioning commands  %%%%%%%%%%%%%%%%
%
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%  Lists %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
\newskip\topsepi \topsepi6\p@ \@plus2\p@%
\newskip\topsepii \topsepii2pt%
\newskip\topsepiii \topsepiii2pt%
\newskip\itemsepi \itemsepi0pt
\newskip\itemsepii \itemsepii0pt
\newskip\itemsepiii \itemsepiii0pt
\newdimen\LabelSep \LabelSep4.7pt
%
\def\@listI{\leftmargin\leftmargini
            \labelwidth\leftmargini
            \advance\labelwidth-\labelsep
            \parsep 0\p@%
            \topsep \topsepi
            \itemsep\itemsepi}%
\let\@listi\@listI
\@listi
\def\@listii {\leftmargin\leftmarginii
              \labelwidth\leftmarginii
              \advance\labelwidth-\labelsep
              \topsep\topsepii
              \parsep 0pt
              \itemsep\itemsepii}
\def\@listiii {\leftmargin\leftmarginiii
              \labelwidth\leftmarginiii
              \advance\labelwidth-\labelsep
              \topsep\topsepiii
              \parsep 0pt
              \itemsep\itemsepiii}
\def\@listiv {\leftmargin\leftmarginiv
              \labelwidth\leftmarginiv
              \advance\labelwidth-\labelsep}
\def\@listv  {\leftmargin\leftmarginv
              \labelwidth\leftmarginv
              \advance\labelwidth-\labelsep}
\def\@listvi {\leftmargin\leftmarginvi
              \labelwidth\leftmarginvi
              \advance\labelwidth-\labelsep}
%
\setlength\leftmargini  {2.5em}
\setlength\leftmarginii  {2.2em}
\setlength\leftmarginiii {1.87em}
\setlength\leftmarginiv  {1.7em}
\setlength\leftmarginv  {1em}
\setlength\leftmarginvi {1em}
\setlength\leftmargin    {\leftmargini}
%
\setlength  \labelsep  {\LabelSep}
\setlength  \labelwidth{\leftmargini}
\addtolength\labelwidth{-\labelsep}
%
\renewcommand\theenumi{\arabic{enumi}}
\renewcommand\theenumii{\alph{enumii}}
\renewcommand\theenumiii{\roman{enumiii}}
\renewcommand\theenumiv{\Alph{enumiv}}
\newcommand\labelenumi{\theenumi.}
\newcommand\labelenumii{\theenumii.}
\newcommand\labelenumiii{\theenumiii.}
\newcommand\labelenumiv{\theenumiv.}
\renewcommand\p@enumii{\theenumi}
\renewcommand\p@enumiii{\theenumi(\theenumii)}
\renewcommand\p@enumiv{\p@enumiii\theenumiii}
\font\lcir = lcircle10 at 10pt%
\newcommand\bulls{\raise1.5pt\hbox{\lcir\char'162}}
\def\textbullet{\leavevmode\raise1.2pt\hbox{\bulls}}
\def\textasteriskcentered{\leavevmode\raise-1.5pt\hbox{*}}
\def\textperiodcentered{\leavevmode\raise1.5pt\hbox{\bulls}}
\newcommand\labelitemi{\textbullet}
\newcommand\labelitemii{\normalfont\bfseries \textendash}
\newcommand\labelitemiii{\textasteriskcentered}
\newcommand\labelitemiv{\textperiodcentered}
%
\newenvironment{description}
               {\list{}{\labelwidth\z@ \itemindent-\leftmargin
                        \let\makelabel\descriptionlabel}}
               {\endlist}
\newcommand\descriptionlabel[1]{\hspace\labelsep
                                \normalfont\bfseries #1}
%
\newenvironment{verse}
               {\let\\=\@centercr
                \list{}{\itemsep\z@
                        \itemindent-1.5em%
                        \listparindent\itemindent
                        \rightmargin\leftmargin
                        \advance\leftmargin 1.5em}%
                \item[]}
               {\endlist}
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%  End Lists %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%  Quotes %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
\newenvironment{quote}{\list{}{\rightmargin\leftmargin}%
                \item[]}
               {\endlist}
%
% quotation is used by some packages and by the LaTeX tagging layer.
% Define it explicitly (standard-class compatible).
\newenvironment{quotation}
  {\list{}{\listparindent 1.5em%
           \itemindent    \listparindent%
           \rightmargin   \leftmargin%
           \parsep        \z@ \@plus\p@}%
   \item[]}
  {\endlist}
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%  End Quotes %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%  Enumerate list %%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
\newskip\listtextleftmargin\listtextleftmargin 0pt%
\newskip\listtextleftmarginii\listtextleftmarginii0pt%
\newskip\listtextleftmarginiii\listtextleftmarginiii0pt%
\newskip\listtextrightmargin\listtextrightmargin0pt%
\newskip\listlabelleftskip \listlabelleftskip0pt%
\newskip\listlabelleftskipii \listlabelleftskipii0pt%
\newskip\listlabelleftskipiii \listlabelleftskipiii0pt%
\newskip\abovelistskipi\abovelistskipi12pt%
\newskip\belowlistskipi\belowlistskipi12pt%
\newskip\abovelistskipii\abovelistskipii0pt%
\newskip\belowlistskipii\belowlistskipii0pt%
\newskip\abovelistskipiii\abovelistskipiii0pt%
\newskip\belowlistskipiii\belowlistskipiii0pt%
\newskip\labelsepi \labelsepi5pt
\newskip\labelsepii \labelsepii5.2pt
\newskip\labelsepiii \labelsepiii\z@
\newdimen\enumdimwd
\newif\iflabelrightalign\labelrightaligntrue
%
\def\listdevicefonti{}
\def\listdevicefontii{}
\def\listdevicefontiii{}
\def\textlistlabel{}
%
\def\enummax#1{%
  \labelsep\csname labelsep\romannumeral\the\@enumdepth\endcsname
  \ifdim\listtextleftmargin>\z@\labelsepi0pt\fi
  \ifdim\listtextleftmarginii>\z@\labelsepii0pt\fi
  \ifdim\listtextleftmarginiii>\z@\labelsepiii0pt\fi
  \setbox\tempbox\hbox{\csname listdevicefont\romannumeral\the\@enumdepth\endcsname#1\hskip\labelsep}%
  \enumdim\wd\tempbox
  \setbox\tempbox\hbox{\csname listdevicefont\romannumeral\the\@enumdepth\endcsname#1}%
  \enumdimwd\wd\tempbox
  \expandafter\global\csname leftmargin\romannumeral\the\@enumdepth\endcsname\enumdim
  \ifdim\listtextleftmargin>\z@
     \leftmargini\listtextleftmargin
     \ifdim\listlabelleftskip>\z@
        \advance\leftmargini-\listlabelleftskip
     \fi
  \fi
  \ifdim\listtextleftmarginii>\z@
     \leftmarginii\listtextleftmarginii
     \ifdim\listlabelleftskipii>\z@
        \advance\leftmarginii-\listlabelleftskipii
     \fi
  \fi
  \ifdim\listtextleftmarginiii>\z@
     \leftmarginiii\listtextleftmarginiii
     \ifdim\listlabelleftskipiii>\z@
        \advance\leftmarginiii-\listlabelleftskipiii
     \fi
  \fi
  \ifdim\listlabelleftskip>\z@
     \advance\leftmargini\listlabelleftskip
  \fi
  \ifdim\listlabelleftskipii>\z@
     \advance\leftmarginii\listlabelleftskipii
  \fi
    \ifdim\listlabelleftskipiii>\z@
     \advance\leftmarginiii\listlabelleftskipiii
  \fi}
%
\enummax{1.}
%
\def\enumerate{\@ifnextchar[{\@enumerate}{\@enumerate[\csname label\@enumctr\endcsname]}}%%
%
\def\@enumerate[#1]{\par
      \ifnum \@enumdepth >3 \@toodeep\else
      \advance\@enumdepth\@ne
      \edef\@enumctr{enum\romannumeral\the\@enumdepth}%
      \setcounter{\@enumctr}{1}\enummax{#1}%
      \list
                                                    {\csname label\@enumctr\endcsname}{\usecounter{\@enumctr}%
      \topsep\csname abovelistskip\romannumeral\the\@enumdepth\endcsname
      \itemsep\csname itemsep\romannumeral\the\@enumdepth\endcsname
      \listfont %
      \ifnum \@enumdepth=1
         \rightmargin\listtextrightmargin
         \advance\rightmargin\rightskip
         \advance\leftmargin\leftskip
         \tempdimen\leftmargini
         \advance\tempdimen-\labelsep
         \def\makelabel##1{\hbox to \tempdimen{\hskip\listlabelleftskip{\csname listdevicefont\romannumeral\the\@enumdepth\endcsname\hbox to \enumdimwd{\iflabelrightalign\hss\fi\textlistlabel##1}}}}%
      \else
      \ifnum \@enumdepth=2
         \tempdimen\leftmarginii
         \advance\tempdimen-\labelsep
         \def\makelabel##1{\hbox to \tempdimen{\hskip\listlabelleftskipii{\csname listdevicefont\romannumeral\the\@enumdepth\endcsname\hbox to \enumdimwd{\iflabelrightalign\hss\fi##1}}}}%
      \else
         \ifnum \@enumdepth=3
         \tempdimen\leftmarginiii
         \advance\tempdimen-\labelsep
         \def\makelabel##1{\hbox to \tempdimen{\hskip\listlabelleftskipiii{\csname listdevicefont\romannumeral\the\@enumdepth\endcsname\hbox to \enumdimwd{\iflabelrightalign\hss\fi##1}}}}%
     \else
         \def\makelabel##1{\hss\llap{\csname listdevicefont\romannumeral\the\@enumdepth\endcsname##1}}%
      \fi\fi
      \fi}\fi}
%
\def\endenumerate{\@topsepadd\csname belowlistskip\romannumeral\the\@enumdepth\endcsname\endlist}%
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%% itemize (bullet) %%%%%%%%%%%%%%%%%%%%%%%%%%
%
\newdimen\itemleftmargin \itemleftmargin 0.6cm%1pt%\z@ % won't be active in enumerate
\newdimen\itemlabelsep \itemlabelsep5.5\p@ % labelsep in itemize for all levels
%
\def\itemize{%
  \ifnum \@itemdepth >3 \@toodeep\else\ifnum\@enumdepth>0\@itemdepth\@enumdepth\fi \advance\@itemdepth \@ne
     \edef\@itemitem{labelitem\romannumeral\the\@itemdepth}%
     \list{\csname\@itemitem\endcsname}%
        {%
        \topsep\csname abovelistskip\romannumeral\the\@itemdepth\endcsname%\fi
        \itemsep\csname itemsep\romannumeral\the\@itemdepth\endcsname
        \labelsep5pt%\itemlabelsep
        \listfont
        \setbox\tempbox\hbox{\csname\@itemitem\endcsname}
        \csname leftmargin\romannumeral\the\@itemdepth\endcsname\wd\tempbox
        \advance\csname leftmargin\romannumeral\the\@itemdepth\endcsname\itemlabelsep
        \ifnum\@itemdepth=\@ne\ifnum\@enumdepth=0 % if not inside an enumerate
           \rightmargin\listtextrightmargin
           \advance\rightmargin\rightskip
           \advance\csname leftmargin\romannumeral\the\@itemdepth\endcsname\itemleftmargin
           \advance\leftmargini\leftskip
        \else
        \advance\csname leftmargin\romannumeral\the\@itemdepth\endcsname\itemleftmargin
           \advance\leftmarginii\leftskip
        \fi\fi
        \leftmargin\csname leftmargin\romannumeral\the\@itemdepth\endcsname
        \def\makelabel##1{\hss\llap{##1}}}
   \fi}%
%
\def\enditemize{%
\@topsepadd\csname belowlistskip\romannumeral\the\@itemdepth\endcsname%\fi
\endlist}
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%  Floats %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
\setcounter{topnumber}{5}
\renewcommand\topfraction{.9}
\setcounter{bottomnumber}{5}
\renewcommand\bottomfraction{.9}
\setcounter{totalnumber}{10}
\renewcommand\textfraction{.09}
\renewcommand\floatpagefraction{.901}
\setcounter{dbltopnumber}{1}
\renewcommand\dbltopfraction{.9}
\renewcommand\dblfloatpagefraction{.901}
%
\newlength\abovecaptionskip
\newlength\belowcaptionskip
\setlength\abovecaptionskip{9.5\p@}
\setlength\belowcaptionskip{.5\p@}
%
\def\FigName{figure}
%
\long\def\@makecaption#1#2{%
    \ifx\FigName\@captype
      \vskip\abovecaptionskip
      \@makefigurecaption{#1}{#2}%
    \else
      \@maketablecaption{#1}{#2}%
      \vskip\belowcaptionskip%
    \fi%
}
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%  Figures %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
\newcounter{figure}
\renewcommand\thefigure{\@arabic\c@figure}
\def\fps@figure{bp}
\def\ftype@figure{1}
\def\ext@figure{lof}
\def\fnum@figure{\figurename\ \thefigure}
\newenvironment{figure}
               {\@float{figure}}
               {\end@float}
\newenvironment{figure*}
               {\@dblfloat{figure}}
               {\end@dblfloat}
%
%
\def\@makefigurecaption#1#2{%
  \vskip\abovecaptionskip
  \sbox\@tempboxa{\figcaptionfont{\figcaptionnumfont #1.}\enspace #2}%
  \ifdim \wd\@tempboxa >\hsize
    {\figcaptionfont{\figcaptionnumfont #1.}\enspace #2\par}
  \else
    \hbox to\hsize{\hfil\box\@tempboxa\hfil}%
  \fi
  \vskip\belowcaptionskip}
%
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%  Tables %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
\newcounter{table}
\renewcommand\thetable{\@arabic\c@table}
\def\fps@table{bp}
\def\ftype@table{2}
\def\ext@table{lot}
\def\fnum@table{\tablename\ \thetable}
\newenvironment{table}
               {\@float{table}}
               {\end@float}
\newenvironment{table*}
               {\@dblfloat{table}}
               {\end@dblfloat}
%
\def\@maketablecaption#1#2{%
    {\tablecaptionfont\noindent{\tablecaptionnumfont#1.}\enspace #2\vphantom{y}\par}}%
%
\def\toprule{\\[-10pt]\Hline\\[-12pt]\Hline\\[-9pt]}%
\def\colrule{\\[-12pt]\Hline\\[-9pt]}%
\def\botrule{%%
\\[-11pt]\Hline}%
%
\def\Hline{%
  \noalign{\ifnum0=`}\fi\hrule \@height .25pt \futurelet%\@height \arrayrulewidth
   \@tempa\@xhline}
%
\newenvironment{tabnote}{\par\addvspace{5pt}%
  \noindent\tabnotefont\ignorespaces%
  }{\par}
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%  End Floats %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%  Math %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
\setlength\arraycolsep{1.5\p@}
\setlength\tabcolsep{6\p@}
\setlength\arrayrulewidth{.4\p@}
\setlength\doublerulesep{2\p@}
\setlength\tabbingsep{\labelsep}
\setlength\fboxsep{3\p@}
\setlength\fboxrule{.4\p@}
%
\setlength\columnsep{18\p@}
\setlength\columnseprule{0\p@}
%
\jot=3pt
%
% Use amsmath's \text (robust, and avoids legacy font-size internals like \tf@size).
\RequirePackage{amsmath}
%
\mathindent1em%
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%  End Math %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%  Footnote %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
\renewcommand\footnoterule{%
  \kern-3\p@
  \hrule width6.5pc height.25pt%
  \kern 5\p@}
% Footnote formatting is handled by footmisc (loaded at end of class)
% to get robust hanging-indents plus the journal's 9/10pt footnote size.
% (Avoid redefining \@makefntext here, since that overrides footmisc's hang logic.)
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%  End Footnote %%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%  Page styles  %%%%%%%%%%%%%%%%%%%%%%%%%%%
%%
\def\jmonth#1{\gdef\@jmonth{#1}}
\def\jyear#1{\gdef\@jyear{#1}}
\def\jname#1{\gdef\@jname{#1}}
%
\def\@jmonth{}
\def\@jyear{}
\def\@jname{IP Paris}
%
\def\oddfolio{{\foliofont\thepage}}
\def\evenfolio{{\foliofont\thepage}}
%
\newcommand*\IPParisHeaderText{DRAFT MANUSCRIPT}
%
% Running-head text is captured into persistent macros rather than read
% back from \leftmark/\rightmark at shipout time.
\newcommand\ipparis@leftmark{}
\newcommand\ipparis@rightmark{}
\let\ipparis@orig@markboth\markboth
\renewcommand\markboth[2]{%
  \gdef\ipparis@leftmark{#1}%
  \gdef\ipparis@rightmark{#2}%
  \ipparis@orig@markboth{#1}{#2}%
}
%
\def\ps@headings{%
    \def\@evenhead{{\rhfont\ipparis@leftmark}\hfil{\rhfont\IPParisHeaderText}}%
    \def\@oddhead{{\rhfont\IPParisHeaderText}\hfil{\rhfont\ipparis@rightmark}}%
    \def\@evenfoot{\hbox to \textwidth{\rhfont\evenfolio\hfill \@jname, \@jyear\ \@jmonth}}%
    \def\@oddfoot{\hbox to \textwidth{\rhfont \@jname, \@jyear\ \@jmonth\hfill\oddfolio}}%
    \let\@mkboth\markboth
}
%
\def\ps@empty{%
      \def\@oddfoot{}%
      \let\@evenfoot\@oddfoot
      \def\@evenhead{}%
      \def\@oddhead{}%
      \let\@mkboth\markboth
      \let\sectionmark\@gobble}
%
\def\ps@plain{\let\@mkboth\@gobbletwo%
       \def\@evenhead{\hbox to \textwidth{\hfill\rhfont DRAFT}}%
       \def\@oddhead{\hbox to \textwidth{\rhfont DRAFT\hfill}}%
       \def\@evenfoot{\hbox to \textwidth{\rhfont\thepage\hfill \@jname, \@jyear\ \@jmonth}}%
       \def\@oddfoot{\hbox to \textwidth{\rhfont \@jname, \@jyear\ \@jmonth\hfill\thepage}}%
}%
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%  End Page styles  %%%%%%%%%%%%%%%%%%%%%%%%
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%  Bibliography Section   %%%%%%%%%%%%%%%%%%
%
\newdimen\bibitemsep
\newdimen\bibparsep
\newdimen\biblabelsep
%
\setlength\bibitemsep  {0pt}
\setlength\bibparsep  {0pt}
\setlength\biblabelsep  {4.7pt}
%
\newenvironment{thebibliography}[1]{\overfullrule0pt%
     \bibliofont%
     \global\labelsepi0pt
     \global\LabelSep0pt
     \global\leftmargini0pt
     \section{\bibname}
          \def\@biblabel##1{{[##1]}}%
           \list{\@biblabel{\arabic{enumiv}}}%
           {%
	     \leftskip0pt
           \leftmargin.001pt
           \labelsep\biblabelsep
	   \listparindent0pt
           \itemindent4.5pt
           \advance\itemindent\biblabelsep
           \itemsep\bibitemsep
           \parsep\bibparsep
           \usecounter{enumiv}%
           \let\p@enumiv\@empty
           \renewcommand\theenumiv{\arabic{enumiv}}}%
     \sfcode`\.=\@m}
     {\def\@noitemerr
     {\@latex@warning{Empty `thebibliography' environment}}%
     \endlist%
     \reset@font}
%
\newcommand\newblock{}
%
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%  End Bibliography Section %%%%%%%%%%%%%%%%
%
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%  Appendix  %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
\newcommand\appendix{\par
  \renewcommand\thesection{\Alph{section}}
  \setcounter{section}{1}%
  \setcounter{equation}{0}%
  \let\section\subsection
}
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% End Appendix %%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% Output Routine  %%%%%%%%%%%%%%%%%%%%%%%%%%
%%
\def\@outputpage{%
\begingroup           % the \endgroup is put in by \aftergroup
  \let \protect \noexpand
  \@resetactivechars
  \@parboxrestore
  \shipout \vbox{%
    \set@typeset@protect
    \aftergroup \endgroup
    \aftergroup \set@typeset@protect
                                % correct? or just restore by ending
                                % the group?
  \if@specialpage
    \global\@specialpagefalse\@nameuse{ps@\@specialstyle}%
  \fi
  \if@twoside
    \ifodd\count\z@ \let\@thehead\@oddhead \let\@thefoot\@oddfoot
         \let\@themargin\oddsidemargin
    \else \let\@thehead\@evenhead
       \let\@thefoot\@evenfoot \let\@themargin\evensidemargin
    \fi
  \fi
  \reset@font
  \normalsize
  \baselineskip\z@skip \lineskip\z@skip \lineskiplimit\z@
    \@begindvi
    \vskip \topmargin
    \moveright\@themargin \vbox {%
      \setbox\@tempboxa \vbox to\headheight{%
        \vfil
        \color@hbox
          \normalcolor
          \hb@xt@\textwidth {%
            \let \label \@gobble
            \let \index \@gobble
            \let \glossary \@gobble %% 21 Jun 91
            \@thehead
            }%
        \color@endbox
        }%                        %% 22 Feb 87
      \dp\@tempboxa \z@
      \box\@tempboxa
      \vskip \headsep
      \box\@outputbox
      \baselineskip \footskip
      \color@hbox
        \normalcolor
        \hb@xt@\textwidth{%
          \let \label \@gobble
          \let \index \@gobble      %% 22 Feb 87
          \let \glossary \@gobble   %% 21 Jun 91
          \@thefoot
          }%
      \color@endbox
      }%
    }%
\global \@colht \textheight
\stepcounter{page}%
\let\firstmark\botmark
}
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% End Output Routine  %%%%%%%%%%%%%%%%%%%%%%
%
%
\def\thanks#1{\footnotemark
    \protected@xdef\@thanks{\@thanks
        \protect\footnotetext[\the\c@footnote]{#1}}%
}
%
%
\def\eqnarray{\stepcounter{equation}%
\def\@currentlabel{\p@equation\theequation}%
\global\@eqnswtrue\m@th%
\mathindent10pt%
\global\@eqcnt\z@\tabskip\mathindent%
\let\\\@eqncr%
$$\everycr{}\halign to\displaywidth\bgroup\hskip\@centering%
$\displaystyle\tabskip\z@skip{##}$\@eqnsel&\global\@eqcnt\@ne%
\hskip\tw@\arraycolsep\hfil${##}$\hfil%
&\global\@eqcnt\tw@\hskip\tw@\arraycolsep%
$\displaystyle{##}$\hfil%
\tabskip\@centering&\global\@eqcnt\thr@@%
\hbox to\z@\bgroup\hss##\egroup\tabskip\z@skip\cr}
%
\DeclareRobustCommand{\[}{\begin{equation*}}
\DeclareRobustCommand{\]}{\end{equation*}}
%%
%%%%%%%%%%%%%%%%%%%%%%%%% Initialization  %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
\RequirePackage{graphicx}
% Ensure graphics are actually included even if the document is compiled with a
% global 'draft' option.
\setkeys{Gin}{draft=false}
\pagestyle{headings}
\pagenumbering{arabic}
% hyperref: load without low-level PDF options so it plays nicely with
% \DocumentMetadata (PDF management + tagging). Configure via \hypersetup.
\RequirePackage{hyperref}
\hypersetup{colorlinks=true,citecolor=blue,urlcolor=blue,linkcolor=blue,draft=false}
\RequirePackage{xurl}
\RequirePackage{doi}
\renewcommand{\doitext}{https://doi.org/}
\RequirePackage{siunitx}
\urlstyle{same} % keeps URL font size the same as what commes before it (so in text it is text size, in footnote it is footnote size)
%
\medmuskip=4mu
\thickmuskip=5mu
%
\@lowpenalty   51
\@medpenalty  151
\@highpenalty 301
%
\@beginparpenalty -\@lowpenalty
\@endparpenalty   -\@lowpenalty
\@itempenalty     -\@lowpenalty
%%
\tolerance 1414
\hbadness 1414
\emergencystretch 1.5em
\hfuzz 0.3pt
\widowpenalty=10000
\clubpenalty10000
\vfuzz \hfuzz
\frenchspacing
%
\voffset-6pc
\hoffset-6pc
%
% --- For cleveref: make appendix references say "Appendix" instead of "Sec." ---
\AtBeginDocument{%
  \@ifpackageloaded{cleveref}{%
    % Define the appendix type formatting (only used if section/etc are aliased to it).
    \crefformat{appendix}{\textsc{Appendix~#2#1#3}}%
    \Crefformat{appendix}{\textsc{Appendix~#2#1#3}}%
    \crefmultiformat{appendix}{\textsc{Appendices~#2#1#3}}{ and \textsc{#2#1#3}}{, \textsc{#2#1#3}}{, and \textsc{#2#1#3}}%
    \Crefmultiformat{appendix}{\textsc{Appendices~#2#1#3}}{ and \textsc{#2#1#3}}{, \textsc{#2#1#3}}{, and \textsc{#2#1#3}}%
    % Patch \appendix to alias section-like counters to the appendix type.
    \let\ipparis@origappendix\appendix
    \renewcommand{\appendix}{%
      \ipparis@origappendix
      \crefalias{section}{appendix}%
      \crefalias{subsection}{appendix}%
      \crefalias{subsubsection}{appendix}%
    }%
  }{}%
}
\RequirePackage[hang]{footmisc}
\renewcommand{\footnotelayout}{%
  \fontsize{9pt}{10pt}\selectfont
}
\setlength{\footnotemargin}{0.85em}
\endinput
