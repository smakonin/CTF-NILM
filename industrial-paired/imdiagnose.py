from pathlib import Path
out=Path(__file__).resolve().parent
src=out.parent/'imdeld/factory_test.py'
s=src.read_text().replace("out=Path(__file__).resolve().parent","out=Path(__file__).resolve().parent.parent/'imdeld'").replace("ix)[ok].sum()/3.6e6))","ix)[ok].sum()/3.6e6,y[sl][ok&~av].sum(dtype=float)/3.6e6))").replace("'tracker','benchmark']","'tracker','benchmark','missing_kWh']").replace("out/'factory_daily.csv'","out.parent/'industrial-paired/imdeld_diagnostic.csv'")
import sys
sys.path.insert(0,str(src.parent))
exec(compile(s,str(src),'exec'))
