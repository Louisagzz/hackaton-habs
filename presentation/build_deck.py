"""Build the editable PowerPoint, embedded notes and same-layout presentation PDF."""
import argparse
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Pt
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen.canvas import Canvas

W, H = 960, 540
INK, MUTED, TEAL, ORANGE = '#182B38', '#536972', '#076C66', '#B44F2C'
PAPER, WHITE, LINE = '#F7F7F1', '#FFFFFF', '#D6DDD9'


def words(text, width, size, font):
    lines = []
    for para in text.split('\n'):
        buffer = ''
        for word in para.split():
            test = (buffer + ' ' + word).lstrip()
            if buffer and stringWidth(test, font, size) > width:
                lines.append(buffer)
                buffer = word
            else:
                buffer = test
        lines.append(buffer)
    return lines


class Deck:
    def __init__(self, path):
        self.ppt = Presentation()
        self.ppt.slide_width = Pt(W)
        self.ppt.slide_height = Pt(H)
        self.ppt.core_properties.author = 'HABS Team 11'
        self.ppt.core_properties.title = 'What does physiology add?'
        self.pdf = Canvas(str(path / 'Team11_Presentation.pdf'), pagesize=(W,H))
        self.pdf.setAuthor('HABS Team 11')
        self.pdf.setTitle('What does physiology add?')
        self.out = path

    @staticmethod
    def rgb(color):
        return RGBColor.from_string(color[1:].upper())

    def rect(self,x,y,w,h,fill):
        from pptx.enum.shapes import MSO_SHAPE
        shape=self.sl.shapes.add_shape(MSO_SHAPE.RECTANGLE,Pt(x),Pt(y),Pt(w),Pt(h))
        shape.fill.solid()
        shape.fill.fore_color.rgb=self.rgb(fill)
        shape.line.fill.background()
        self.pdf.setFillColor(HexColor(fill))
        self.pdf.rect(x,H-y-h,w,h,fill=1,stroke=0)

    def text(self,text,x,y,w,size=22,color=INK,bold=False,line_height=None):
        font='Helvetica-Bold' if bold else 'Helvetica'
        line_height=line_height or size*1.22
        paragraphs=words(text,w,size,font)
        for i,line in enumerate(paragraphs):
            y1=y+i*line_height
            assert y1+size<H-4,(line,y1)
            shape=self.sl.shapes.add_textbox(Pt(x),Pt(y1),Pt(w+3),Pt(size*1.37))
            frame=shape.text_frame
            frame.word_wrap=False
            frame.margin_left=frame.margin_right=frame.margin_top=frame.margin_bottom=0
            p=frame.paragraphs[0]
            p.text=line
            p.font.name='Arial'
            p.font.size=Pt(size)
            p.font.bold=bold
            p.font.color.rgb=self.rgb(color)
            self.pdf.setFillColor(HexColor(color))
            self.pdf.setFont(font,size)
            self.pdf.drawString(x,H-y1-size*.82,line)

    def image(self,path,x,y,w,h):
        with Image.open(path) as im:
            aw,ah=im.size
        scale=min(w/aw,h/ah)
        mw,mh=aw*scale,ah*scale
        px,py=x+(w-mw)/2,y+(h-mh)/2
        self.sl.shapes.add_picture(str(path),Pt(px),Pt(py),Pt(mw),Pt(mh))
        self.pdf.drawImage(ImageReader(str(path)),px,H-py-mh,mw,mh)

    def start(self,k,kicker,title,speaker,notes):
        self.sl=self.ppt.slides.add_slide(self.ppt.slide_layouts[6])
        self.sl.notes_slide.notes_text_frame.text=f'{speaker}\n\n{notes}'
        self.rect(0,0,W,H,PAPER)
        self.rect(0,0,W,7,TEAL)
        self.text(kicker.upper(),56,31,820,14,TEAL,True)
        self.text(title,56,59,852,35,INK,True)
        self.rect(56,501,848,1,LINE)
        self.text(f'HABS TEAM 11  /  {speaker.upper()}',56,506,840,11,MUTED,True)
        self.text(f'{k:02d}',882,506,28,11,MUTED,True)

    def end(self):
        self.pdf.showPage()

    def save(self):
        self.ppt.save(str(self.out/'Team11_Presentation.pptx'))
        self.pdf.save()

    def inset(self,label,body,x,y,w=407,h=141):
        self.rect(x,y,w,h,WHITE)
        self.text(label,x+20,y+16,w-40,21,TEAL,True)
        self.text(body,x+20,y+55,w-40,19,INK)

    def callout(self,text,y=437):
        self.rect(56,y,848,49,INK)
        self.text(text,73,y+13,809,17,WHITE,True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('figures',type=Path)
    parser.add_argument('notes',type=Path)
    parser.add_argument('out',type=Path)
    a=parser.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    parsed=re.split(r'^## \d+\. ',a.notes.read_text(),flags=re.M)[1:]
    notes=[(chunk.splitlines()[0].split(' · ')[-1],chunk.partition('\n')[2].strip())
           for chunk in parsed]
    if len(notes)!=10 or any(not s or not n for s,n in notes):
        raise ValueError('Expected ten slide note sections')
    d=Deck(a.out)
    with TemporaryDirectory() as tm:
        t=Path(tm)
        for name in ['fig1_variance_shares','level1_primary','level1_sensitivity','phase6_simultaneous_intervals','two_level_framework','session_retrieval_release']:
            subprocess.run(['pdftoppm','-r','165','-png','-singlefile',
                            str(a.figures/f'{name}.pdf'),str(t/name)],check=True)
        def start(k,kicker,title):
            d.start(k,kicker,title,*notes[k-1])

        start(1,'Research question','What does physiology add?')
        d.text('One video can elicit a shared response.\nOne viewer can rate it differently on another day.',56,153,840,31,INK,True,45)
        d.inset('Population pretest','Can recordings from a panel improve predictions for a new video?',56,286)
        d.inset('Individual prediction','Can physiology improve a later-day rating beyond stimulus and prior ratings?',497,286)
        d.end()

        start(2,'Dataset and measurement','Quality checks define the usable sample')
        d.inset('Release-wide ratings','27,221 rated trials\n252 rated videos',56,135)
        d.inset('Development recordings','226 video recordings\n108 participant IDs',497,135)
        d.text('256 verified video files',56,307,820,26,TEAL,True)
        d.text('Onset, end marker and channel quality checked. EEG and respiration formed the primary physiology block. Gaze, pupil and unverified ECG were excluded.',56,351,813,21,INK)
        d.callout('All 74 originally reserved IDs were excluded from Level 1.')
        d.end()

        start(3,'Original study design','Two tasks with different held-out units')
        d.image(t/'two_level_framework.png',55,112,850,291)
        d.callout('Within each level, ask what physiology adds to information already available.')
        d.end()

        start(4,'Rating structure','Viewers agree on clips they have seen')
        d.image(t/'fig1_variance_shares.png',56,132,588,270)
        d.text('Full-panel reliability',666,151,232,19,TEAL,True)
        d.text('0.976  arousal\n0.995  valence',666,197,236,25,INK,True,41)
        d.text('Retrospective viewer-centered split halves',666,315,226,17,MUTED)
        d.callout('Reliability on familiar clips does not establish unseen-theme prediction.')
        d.end()

        start(5,'Feature blocks','What did the models actually observe?')
        d.inset('Six audiovisual measurements','Grayscale intensity and variation\nMean and peak frame change\nMean and peak digital audio level',56,143,407,192)
        d.inset('Panel physiology','Quality-screened EEG bandpower and respiration. Compact EEG and skin conductance in matched sensitivities.',497,143,407,192)
        d.text('This sensory baseline describes image and audio properties. It cannot isolate emotional content.',56,362,842,20)
        d.callout('Opening 10.25 seconds, with an 8-second sensitivity.')
        d.end()

        start(6,'Level 1 results','Arousal improved in the point estimate')
        d.image(t/'level1_primary.png',55,124,560,270)
        d.text('244 videos · 84 themes',631,143,270,18,TEAL,True)
        d.text('0.936 to 0.885',631,193,270,31,INK,True)
        d.text('Arousal MAE',631,236,270,17,MUTED)
        d.text('Change: −0.051\n95% simultaneous interval\n[−0.123, +0.022]',631,283,265,19,INK,False,26)
        d.callout('The interval crosses zero. Valence showed no established gain.')
        d.end()

        start(7,'Original calibration method','Cross-Day Residual Adaptation')
        d.inset('What the model adds','Stimulus expectation\nShrunken rating tendency',56,130,407,144)
        d.inset('Physiological corrections','Population residual\nPersonalized ridge slope',497,130,407,144)
        d.text('Historical reserved V1',56,299,848,18,TEAL,True)
        d.text('19 held IDs · 742 queries · 10 previous-day ratings',56,330,842,23,INK,True)
        d.text('Ratings 1.6604 → neural CDRA 1.6510 MAE\nPaired change −0.0094 [−0.0490, +0.0340]',56,366,848,20)
        d.callout('CDRA established a calibration test. Reliable superiority was not established.')
        d.end()

        start(8,'Six phases and representation diagnostics','Session information in EEG representations')
        d.text('Ten initial fits',56,142,350,21,TEAL,True)
        d.text('Five EEG architectures, each with direct and stimulus-residual objectives.',56,181,345,20)
        d.text('LaBraM adaptation',56,252,348,21,TEAL,True)
        d.text('Cached embeddings, attention pooling, partial tuning, LoRA and rest conditioning.',56,289,350,19)
        d.image(t/'session_retrieval_release.png',414,140,487,252)
        d.callout('Session retrieval measures information used by a probe. Its source is unresolved.')
        d.end()

        start(9,'Evaluation controls','Two ways to test what a model learned')
        d.image(t/'phase6_simultaneous_intervals.png',54,139,560,218)
        d.text('Phase 6 · 61 IDs / 2,416 queries',628,125,280,16,TEAL,True)
        d.text('1.572667  ratings\n1.571220  rest EEG\n[−0.01150, +0.00861]',628,155,278,17,INK,True,24)
        d.text('EmoEEG-MC diagnostic',628,254,279,17,TEAL,True)
        d.text('Target-selected C: +13.14 pp binary, +7.66 pp seven-class. Original tuning remains unresolved.',628,288,271,17)
        d.callout('No Phase 6 candidate passed the simultaneous −0.05-point gate.')
        d.end()

        start(10,'Practical implications','Start with the strongest available reference')
        d.inset('Population pretesting','Use audiovisual features first. Report the favorable arousal estimate with its uncertainty.',56,143,407,164)
        d.inset('Cross-day personalization','Prior ratings remain the supported reference for this protocol.',497,143,407,164)
        d.text('A future study could use a new clip catalog, richer sensory measures, prospectively separate viewers and repeated same-video ratings.',56,348,835,21)
        d.callout('The completed evaluation supports neither an emotion-decoding claim nor deployment.')
        d.end()
    d.save()


if __name__=='__main__':
    main()
