import {processingInputs,readEffects,toggleEffects,readProcess,fillProcess,results,drawResults} from './processing.js'
import {fieldSummary,renderFields} from './deposition.js'
import {$,esc,num,dialog,download,table,chart} from './common.js'

export function laserReferences(){
 dialog('Библиотека моделей · лазерное воздействие',`
  <article class="ls-doc">
   <h3>Локальная сетка AMR · деление и объединение</h3>
   <p>На базовой сетке сравниваются скачки плотности и давления на общих гранях с максимумом каждого поля. Ячейки выше порога делятся на восемь в пределах лимита. Остальные группы объединяются. До трёх уровней. Соседи по грани различаются не более чем вдвое. При делении вглубь лимит включает родительские и соседние ячейки для согласования размеров. Через каждую часть грани проходит один поток Русанова с противоположными знаками для соседей. Ограничение Куранта общее. Сетка SPH не дробится. Для сравнения оставьте AMR включённым и задайте лимит 0.</p>
   <a target="_blank" rel="noopener" href="https://www.sciencedirect.com/science/article/pii/0021999189900351">Berger и Colella · локальное измельчение в газовой динамике</a>
   <a target="_blank" rel="noopener" href="https://doi.org/10.1137/100791634">Burstedde, Wilcox, Ghattas · балансировка деревьев AMR</a>
   <h3>Анизотропное и изотропное рассеяние</h3>
   <p>Индикатриса Хеньи — Гринстейна зависит от угла между входящим и выходящим направлениями. Средний косинус g лежит от −0,95 до 0,95. При g = 0 рассеяние изотропное. Для g ≠ 0 веса ординат скорректированы, чтобы сохранять энергию и среднее направление. При узком пике проверьте 8 и 24 направления. Для 24 ординат отдельно устранён поперечный сдвиг первого момента. Рассеяние относится к тепловому полю.</p>
   <a target="_blank" rel="noopener" href="https://articles.adsabs.harvard.edu/pdf/1941ApJ....93...70H">Henyey, Greenstein · угловая зависимость рассеяния</a>
   <h3>Дискретные ординаты · перенос на GPU</h3>
   <p>Восемь или 24 наклонных направления. Потоки выходят через грани пропорционально проекции их площади. Коэффициент рассеяния в м²/кг умножается на плотность газа. Рассеяние меняет направление без нагрева и смены частоты. Поверхность поглощает долю ε и диффузно отражает остаток. Коэффициент 0 отключает рассеяние. При сильной оптической толщине проверяйте сходимость по сетке и углам. Предел 256 проходов. На OpenCL FP64 угловые потоки, рассеяние, отражение и перенос между соседями вычисляет GPU. CPU готовит источники, проверяет сходимость и суммирует энергию.</p>
   <a target="_blank" rel="noopener" href="https://www.sciencedirect.com/science/article/pii/S0010465514002616">Перенос излучения методом дискретных ординат на GPU</a>
   <h3>Столкновительно-радиационная кинетика уровней</h3>
   <p>В режиме CR число частиц на каждом уровне меняется во времени. Ударное возбуждение и снятие возбуждения зависят от температуры и концентрации электронов, весов уровней и эффективной силы столкновений Υ. Спонтанный распад с вероятностью A в с⁻¹ и столкновения решаются совместно с балансом энергии электронов. Энергия возбуждения переносится с газом и высвобождается при распаде. Новые ионы рождаются в основном состоянии. Перепоглощение греет газ. Прямая радиационная накачка уровней и усиление при инверсии не учитываются. При сильном охлаждении электронов проверьте шаг времени. Коэффициент Υ = 0,05 условный.</p>
   <a target="_blank" rel="noopener" href="https://doi.org/10.1088/0004-637X/743/2/206">Скорости возбуждения электронным ударом</a> ·
   <a target="_blank" rel="noopener" href="https://www.sciencedirect.com/science/article/pii/0022407386900464">Нестационарная столкновительно-радиационная модель</a>
   <p>Для сравнения можно отключить CR.</p>
   <a target="_blank" rel="noopener" href="https://eprints.hud.ac.uk/id/eprint/24036/">Chai, Lee, Patankar · рассеяние в методе дискретных ординат</a>
   <h3>Населённости уровней и интенсивность линии</h3>
   <p>В режиме равновесия уровней внутри каждого заряда берётся распределение Больцмана по заданным уровням при температуре тяжёлых частиц. Энергии в см⁻¹ отсчитываются от уровня 0, веса g = 2J + 1. Вакуумная длина волны в нм равна 10⁷ / (Eᵤ − Eₗ). Мощность единицы объёма равна nᵤ A hν в Вт/м³. Перепоглощение учитывает вынужденное излучение. В таблице показаны числа атомов на последнем шаге обмена, максимум мощности до ограничения и энергия после ограничения, до перепоглощения. На графике «Наружу» есть также континуум. Только указанные уровни входят в статистическую сумму. Без полного набора уровней и проверки равновесия это оценка.</p>
   <a target="_blank" rel="noopener" href="https://physics.nist.gov/PhysRefData/Handbook/Tables/silicontable3.htm">NIST · уровни и вероятности переходов Si I</a> ·
   <a target="_blank" rel="noopener" href="https://doi.org/10.1155/2013/423279">Распределение Больцмана и спектр лазерной плазмы</a>
   <h3>Адаптивная сетка факела · перемещение плоскостей</h3>
   <p>После первого появления пара и далее через заданное число активных шагов грани перемещаются по x, y и z. Сгущение происходит у больших градиентов плотности и давления. Пересечения старых и новых объёмов задают доли переноса масс, импульса и энергии. Число ячеек и размеры области постоянны. При нулевом сгущении остаётся равномерная сетка.</p>
   <a target="_blank" rel="noopener" href="https://doi.org/10.1137/0731038">Huang, Ren, Russell · подвижные сетки и равнораспределение</a>
   <h3>Трёхмерный обмен излучением</h3>
   <p>Шесть потоков через общие грани вдоль ±x, ±y, ±z. Каждая ячейка поглощает и испускает свет, передавая выходной поток соседу. На нижней границе учитывается диффузное отражение. На остальных гранях свет уходит из расчётной области. Угловое разрешение ограничено осями. Косые лучи и рассеяние не разрешаются.</p>
   <a target="_blank" rel="noopener" href="https://doi.org/10.2514/3.105">Fiveland · дискретные ординаты в трёхмерном переносе</a>
   <h3>Спектральные линии · профиль Фойгта</h3>
   <p>Профиль Фойгта объединяет доплеровское уширение по температуре тяжёлых частиц и массе атома с заданной полной лоренцевой шириной на половине высоты. Добавка к поглощению пропорциональна доле выбранного заряда. Источник тепловой. В примере нейтрального Si только длины волн взяты из таблицы NIST для воздуха. Для строк с ручным интегралом силы и ширины условны, уровни возбуждения не рассчитываются.</p>
   <a target="_blank" rel="noopener" href="https://physics.nist.gov/PhysRefData/Handbook/Tables/silicontable2.htm">NIST · линии кремния</a>
   <a target="_blank" rel="noopener" href="https://www.sciencedirect.com/science/article/pii/S0030401800005642">Форма и эквивалентные ширины профиля Фойгта</a>
   <a target="_blank" rel="noopener" href="https://doi.org/10.1007/11758549_34">Численное решение уравнений Эйлера на GPU</a>
   <h3>Объёмная плазма · газовая динамика</h3>
   <p>В «Связанном 3D» отметка объёмной плазмы включает сетку x, y, z. Через грани переносятся массы состояний 0…+3, три компоненты импульса и энергия. Поток Русанова, шаг по условию Куранта. Испарение питает нижний ряд, боковые и верхняя грани открыты. Скорость газа общая, температуры электронов и тяжёлых частиц различны. Сетка привязана к исходной плоскости мишени. Магнитных сил и раздельного дрейфа зарядов нет.</p>
   <a target="_blank" rel="noopener" href="https://www.mathnet.ru/eng/zvmmf7987">В. В. Русанов · расчёт взаимодействия ударных волн с препятствиями</a>
   <a target="_blank" rel="noopener" href="https://www.sciencedirect.com/science/article/pii/0169433295003738">Трёхмерное расширение лазерного факела</a>
   <h3>Спектральный перенос</h3>
   <p>Задайте 2–8 полос от нуля до бесконечности. Доля энергии в каждой вычисляется интегрированием закона Планка. Для полосы задаются массовый коэффициент поглощения газа и ε поверхности. Прямой и обратный проход через ячейки по высоте учитывают собственное излучение, поглощение и диффузное отражение. Источник определяется температурой тяжёлых частиц. При выключенном пространственном переносе нет бокового обмена светом и отдельных линий.</p>
   <a target="_blank" rel="noopener" href="https://ojs.cvut.cz/ojs/index.php/PPT/article/view/9046">Многополосное описание излучения плазмы</a>
   <h3>Вязкий нагрев расплава</h3>
   <p>Тепло от молекулярной и вихревой вязкости LES равно потере кинетической энергии при парном вязком обмене. В расчёте учитывается поправка конечного шага. Давление, капиллярные силы и торможение при затвердевании считаются отдельно и в этот источник не входят.</p>
   <a target="_blank" rel="noopener" href="https://planets.utsc.utoronto.ca/~pawel/PHYD57/monaghan-sph2005.pdf">Monaghan · SPH, вязкое нагревание и уравнение энергии</a>
   <h3>Оптика и кинетика на GPU</h3>
   <p>В объёмном режиме OpenCL FP64 рассчитывает экранирование Друде, отражение и нелинейные потери в мишени, перенос по полосам, обмен энергией и переходы между четырьмя зарядами. GPU обновляет массы, импульс и энергию газа методом Русанова. CPU выбирает шаг, адаптирует сетку, готовит свойства вещества и источники Планка, интегрирует движение частиц.</p>
   <a target="_blank" rel="noopener" href="https://www.sciencedirect.com/science/article/pii/S0010465514002616">Дискретные ординаты на CPU и GPU</a>
   <a target="_blank" rel="noopener" href="https://doi.org/10.1088/0953-4075/25/11/026">Нестационарная ионизация в лазерной плазме</a>
   <h3>Связанный 3D · теплоперенос и затвердевание</h3>
   <p>С первого шага частицы SPH несут массу, энтальпию и носители. Соседние частицы обмениваются теплом попарно при гармонической теплопроводности. На плато T плавления энергия меняет жидкую долю. При охлаждении скорость гасится, твёрдые частицы фиксируются и продолжают проводить тепло. Доля повторной кристаллизации релаксирует с заданным временем.</p>
   <a target="_blank" rel="noopener" href="https://doi.org/10.1080/10407790.2017.1293972">Теплопроводность и изменение фазы в SPH</a>
   <a target="_blank" rel="noopener" href="https://www.sciencedirect.com/science/article/pii/S0898122118306175">Лазерное плавление сплава методом SPH</a>
   <h3>Подвижная поверхность и факел</h3>
   <p>На каждом шаге лучи вдоль −z проходят через частицы в порядке текущих координат. Унос массы питает факел с четырьмя зарядами. Давление, экранирование и обратное излучение факела меняют движение и нагрев поверхности. В базовом режиме газ расширяется по независимым столбцам, в объёмном движется по трём осям. Акустический откол доступен отдельно.</p>
   <a target="_blank" rel="noopener" href="https://volkov.eng.ua.edu/Publications/2019-ASME-IMECE-Shah.pdf">Оптические лучи и частицы SPH</a>
   <a target="_blank" rel="noopener" href="https://doi.org/10.7498/aps.75.20251464">Радиационный перенос при лазерной абляции</a>
   <h3>Перенос излучения · серое приближение</h3>
   <p>По шесть направлений вверх и вниз. Пропускание факела exp(−κM/μ), где κ в м²/кг, M в кг/м², μ — косинус угла. Источник определяется температурой тяжёлых частиц. Диффузная непрозрачная поверхность испускает и поглощает с коэффициентом ε. Учитываются отражение, возврат в газ и уход наружу. Спектральные линии, рассеяние и боковой обмен между столбцами не разрешаются.</p>
   <a target="_blank" rel="noopener" href="https://www.sciencedirect.com/science/article/pii/S002240739900237X">Дискретные ординаты в тепловой плазме</a>
   <h3>GPU · парные взаимодействия</h3>
   <p>OpenCL FP64 вычисляет градиенты скорости, вязкость LES, силы и потоки тепла по соседям в 27 ячейках. Выбор GPU отдельный. Нужен системный драйвер. Для проверки повторите опыт на CPU и сравните температуры, скорости, массу и баланс энергии при том же шаге.</p>
   <a target="_blank" rel="noopener" href="https://doi.org/10.1016/j.cpc.2017.12.014">Поиск соседей на GPU</a>
   <h3>Сходимость пространственного Монте-Карло</h3>
   <p>Каждая серия получает отдельный поток. Для A, R, T, U и каждой ячейки берутся точные биномиальные границы Клоппера — Пирсона с поправкой Бонферрони на все ячейки и запланированные проверки. В верхнюю оценку добавлен остаток U. Допуск измеряется в процентных пунктах падающей энергии. При нуле событий верхняя граница остаётся положительной.</p>
   <a target="_blank" rel="noopener" href="https://doi.org/10.1093/biomet/26.4.404">Clopper и Pearson · доверительные границы, 1934</a>
   <a target="_blank" rel="noopener" href="https://doi.org/10.1214/20-AOS1991">Howard и др. · последовательное оценивание, 2021</a>
   <h3>Нелинейная оптика и температура</h3>
   <p>В каждом кольце один прямой проход. Отражение от открытой поверхности пересчитывается по Френелю. n и k зависят от температуры через производные относительно начальной T либо таблицу при длине волны лазера. Внутренние отражения и интерференция отсутствуют.</p>
   <p>Потери интенсивности равны αI + βI², где α = 4πk/[λ(1+I/Isat)] + σN. Одна пара создаётся на энергию 2hν двухфотонного поглощения. Заданная доля энергии возвращается в тепло при распаде носителей. Нулевые β, σ и Isat отключают соответствующие эффекты.</p>
   <a target="_blank" rel="noopener" href="https://doi.org/10.1063/1.2737359">Bristow и др. · двухфотонное поглощение в Si, 2007</a>
   <a target="_blank" rel="noopener" href="https://doi.org/10.1103/PhysRevB.28.3272">Температурная зависимость оптических свойств Si, 1983</a>
   <h3>Плавление, кристаллизация и абляция</h3>
   <p>В осевых ячейках энтальпия учитывает скрытое тепло. Доля расплава при T плавления меняется от 0 до 1. После затвердевания оценка кристаллической доли приближается к доступной доле с заданным временем релаксации. Размер и ориентация зёрен не вычисляются.</p>
   <p>На поверхности при кипении избыток энергии расходуется на испарение и уменьшает массу. Глубина равна сумме толщин испарения и откола за вычетом притока расплава. Отрицательная глубина означает валик. Боковая теплопроводность включается в режиме Навье — Стокса. Введите собственные коэффициенты для рабочего диапазона T и λ. Кнопка примера подставляет только условные числа.</p>
   <a target="_blank" rel="noopener" href="https://doi.org/10.1016/0307-904X(87)90154-5">Энтальпийный метод фазового перехода, 1987</a>
   <a target="_blank" rel="noopener" href="https://doi.org/10.1103/PhysRevLett.53.182">Измерение плавления и повторного роста в Si, 1984</a>
   <a target="_blank" rel="noopener" href="https://journals.rcsi.science/2658-4670/article/view/316743">Численное моделирование лазерной абляции, 2020</a>
   <h3>Гидродинамика расплава</h3>
   <p>Вязкая тонкая плёнка течёт между кольцами под действием градиента поверхностного натяжения и капиллярного давления. Поток на единицу окружности q = h²(dγ/dT)∂ᵣT/(2η) − h³∂ᵣp/(3η), p = −γ∇²H. Здесь h — толщина полностью жидкого слоя, H — высота поверхности, η — вязкость. При dγ/dT &lt; 0 расплав течёт от горячего центра. Масса, тепло и носители переносятся вместе. Нужны малые уклоны, без разбрызгивания и смешения слоёв.</p>
   <a target="_blank" rel="noopener" href="https://doi.org/10.1103/PhysRevFluids.1.063901">Dong и Kondic · эффект Марангони в тонкой плёнке, 2016</a>
   <h3>Навье — Стокс · r, z</h3>
   <p>В полностью жидких ячейках рассчитываются скорость и давление несжимаемой ньютоновской жидкости. На каждом подшаге решается уравнение для давления, чтобы поток через грани сохранял объём. Конвекция переносит импульс, тепло и носители. Учитываются радиальная теплопроводность, вязкость, кривизна, эффект Марангони и давление факела. Дополнительная отдача равна потоку испарённой массы, умноженному на заданную скорость.</p>
   <p>Граница расплава задаётся высотой. Нет отрыва капель, нависаний, смешения разных слоёв и турбулентного замыкания. Карты компонент скорости соответствуют моменту пика модуля в каждой ячейке.</p>
   <a target="_blank" rel="noopener" href="https://math.berkeley.edu/~chorin/chorin68.pdf">Chorin · метод проекции, 1968</a>
   <a target="_blank" rel="noopener" href="https://www.sciencedirect.com/science/article/pii/S2590055223000057">Течение со свободной поверхностью при лазерном плавлении, 2023</a>
   <h3>Механический откол</h3>
   <p>Быстрый нагрев создаёт давление Δp = ΓΔQ/Δz, где Γ — параметр Грюнайзена, ΔQ — мгновенный вклад лазера в тепло на единицу площади. Волна сжатия отражается от свободной поверхности со сменой знака. При превышении прочности на растяжение в твёрдой фазе отделяется верхняя часть кольца. До 12 слоёв, по умолчанию один откол на кольцо, тыльная граница пропускает звук. Карта показывает максимум растяжения в МПа. Развитие трещин и пластичность не рассчитываются.</p>
   <a target="_blank" rel="noopener" href="https://www.nature.com/articles/lsa2016256">Наблюдение лазерного откола металлов, 2017</a>
   <h3>Отслоение на границе материалов</h3>
   <p>Задайте для каждого слоя продольную скорость звука c, Γ и прочность, для каждой пары — прочность сцепления в МПа. Акустический импеданс Z = ρc задаёт коэффициент отражения давления (Z₂−Z₁)/(Z₂+Z₁). При нормальном падении волны последовательно отражаются и проходят через контакты. В таблице видны максимальное растяжение и площадь отделения. Сдвиговые волны и постепенное повреждение не учитываются.</p>
   <a target="_blank" rel="noopener" href="https://pubmed.ncbi.nlm.nih.gov/34168374/">Лазерный откол и измерение адгезии плёнок, обзор 2021</a>
   <a target="_blank" rel="noopener" href="https://www.sciencedirect.com/science/article/abs/pii/S0042207X00002827">Измерение адгезии в многослойных структурах</a>
   <h3>Плазменное экранирование</h3>
   <p>Перед отражением на мишени интенсивность уменьшается в exp(κM) раз. M — масса факела над единицей площади в кг/м². Испарение пополняет её, рассеяние уменьшает с заданным временем. Отколовшиеся фрагменты в факел не входят. Коэффициент κ в м²/кг и время рассеяния требуют калибровки. В этом упрощённом режиме зарядовое состояние не вычисляется.</p>
   <a target="_blank" rel="noopener" href="https://www.nature.com/articles/s41598-024-54928-7">Ослабление излучения облаком абляции, 2024</a>
   <a target="_blank" rel="noopener" href="https://eta.lbl.gov/publications/observation-plasma-shielding">Наблюдение плазменного экранирования по форме импульса</a>
   <h3>Динамика плазмы</h3>
   <p>В каждом кольце облако расширяется в вакуум. Давление совершает работу, превращая тепло в энергию движения. Доля энергии испарившегося вещества и поглощённый свет нагревают газ. Температура и степень однократной ионизации определяются совместно из баланса энергии и уравнения Саха. Электроны меняют отражение и затухание света по модели Друде. Давление действует на расплав в режиме Навье — Стокса.</p>
   <p>Одна эффективная атомная компонента, локальное тепловое равновесие. Расширение вдоль оси, без ударных волн в газе, спектра излучения и неравновесной кинетики. Частота столкновений и поглощение нейтралами требуют калибровки при заданной длине волны.</p>
   <a target="_blank" rel="noopener" href="https://www.sciencedirect.com/science/article/pii/S0925838818334996">Динамика расширения лазерной плазмы</a>
   <a target="_blank" rel="noopener" href="https://www.sciencedirect.com/science/article/pii/S0017931025007227">Тепловая плазма при наносекундной абляции</a>
   <a target="_blank" rel="noopener" href="https://doi.org/10.1088/1361-6463/50/19/193001">Оптический отклик свободных электронов при абляции</a>
   <a target="_blank" rel="noopener" href="https://www.mdpi.com/2076-3417/10/14/4973">Локальное тепловое равновесие и уравнение Саха в лазерной плазме, 2020</a>
   <h3>Свободная поверхность в 3D · SPH и LES</h3>
   <p>Из расчёта r, z выбирается наибольшая поверхностная ванна одного слоя. Её толщина и скорости переносятся на частицы с координатами x, y, z. В 3D решаются уравнения движения слабосжимаемой жидкости с вязкостью, давлением и парным капиллярным притяжением. К скорости можно добавить локальное возмущение вверх. Его энергия учитывается отдельно.</p>
   <p>Подсеточная вязкость Смагоринского νₜ = (Cₛd)²√(2S′:S′) зависит от деформации и шага частиц d. При Cₛ = 0 действует только молекулярная вязкость. Ненулевое значение νₜ само по себе не подтверждает турбулентность. Сравните несколько шагов d и коэффициентов.</p>
   <p>Капля — группа от четырёх частиц без связей с подложкой или оставшимся расплавом. Радиус связи 2,2d. 3D-продолжение изотермическое, с неподвижным дном, без обратного переноса в профиль кратера. Сократите интервал до времени существования жидкой фазы. При толщине менее трёх шагов размер капель особенно чувствителен к сетке.</p>
   <a target="_blank" rel="noopener" href="https://link.springer.com/article/10.1007/s00366-025-02178-0">SPH для ванны расплава при лазерной обработке</a>
   <a target="_blank" rel="noopener" href="https://www.sciencedirect.com/science/article/pii/S0021999115005641">Tartakovsky и Panchenko · парные силы поверхностного натяжения</a>
   <a target="_blank" rel="noopener" href="https://www.sciencedirect.com/science/article/pii/S1738573323002528">Модели LES в слабосжимаемой SPH</a>
   <h3>Многократный откол</h3>
   <p>После каждого разрушения удаляется верхний фрагмент. Волны в остатке продолжают распространяться и отражаются от новой поверхности. На каждом контакте и внутри слоёв отслеживается переход растяжения через порог. Для следующего события нужны два твёрдых соседа и истечение заданной паузы. Пауза — параметр модели, а не измеренное свойство. Предел событий задаётся на кольцо. По журналу можно отделить отслоение от разрушения внутри слоя.</p>
   <a target="_blank" rel="noopener" href="https://www.sciencedirect.com/science/article/pii/S2352492822011849">Расчёт откола под действием лазерной ударной волны</a>
   <a target="_blank" rel="noopener" href="https://www.sciencedirect.com/science/article/pii/S0264127525008639">Откол в тонких фольгах при взаимодействии волн разгрузки</a>
   <h3>Неравновесная плазма · 0…+3</h3>
   <p>Электроны и тяжёлые частицы имеют разные температуры. Численности нейтралов и ионов с зарядами +1, +2, +3 меняются за счёт ударной ионизации и рекомбинации. Электронная плотность равна сумме концентраций ионов с весами 1, 2 и 3. Она влияет на ослабление по Друде и на передачу энергии плазме. Давление обеих компонент ускоряет факел.</p>
   <p>Пороги задаются в эВ, коэффициенты скоростей в м³/с, время обмена в пс. Внутренняя энергия включает энергию ионизации. Затравочные электроны поступают с паром в пределах бюджета энергии. Без них модель не запускает электронный лавинный процесс. Состав на графике взвешен по числу ядер во всём факеле. Это сокращённая кинетика без возбуждённых уровней, переноса излучения и химии смеси.</p>
   <a target="_blank" rel="noopener" href="https://www.sciencedirect.com/science/article/pii/S0584854710002363">Тепловое и химическое неравновесие в лазерной плазме алюминия</a>
   <a target="_blank" rel="noopener" href="https://doi.org/10.1103/PhysRevLett.83.1594">Ионизация и баланс энергии в неравновесной лазерной плазме</a>
   <h3>Карта энергии и нагрев</h3>
   <p>Пакеты стартуют по выбранному профилю пятна и движутся в трёх измерениях. Карта усредняет по азимуту. Ячейка с N поглощениями получает N·E/N₀ джоулей при N₀ траекториях. Для плотности энергии делим на объём кольца π(r₂²−r₁²)Δz. Белые линии отмечают границы слоёв.</p>
   <p>В нагрев одного импульса передаётся только энергия внутри карты. Профиль по времени берётся из «Лазера». Сравните несколько выборок, удвойте радиус и проверьте сходимость пиков. Интервалы Уилсона для суммарных долей не описывают шум отдельных ячеек. Изолированная или фиксированная тыльная сторона задаётся в параметрах лазера.</p>
   <a target="_blank" rel="noopener" href="https://pubmed.ncbi.nlm.nih.gov/9421660/">Wang, Jacques, Zheng · CONV, 1997 · конечный диаметр пучка</a>
   <h3>Электроны и решётка</h3>
   <p>Для проводников при локальном равновесии внутри каждой подсистемы. Электроны получают энергию от TMM или карты Монте-Карло. Мощность обмена G(Te−Tl) в Вт/м³ переходит к решётке при Te &gt; Tl. Каждая подсистема проводит тепло по радиусу и глубине. Контакт одноимённых подсистем идеальный, на фиксированной тыльной границе обе имеют начальную температуру.</p>
   <p>Ce и Cl — раздельные объёмные теплоёмкости, Дж/(м³·К). κe и κl в Вт/(м·К), G в Вт/(м³·К). Таблица Ce(Te) заменяет постоянное Ce. Между узлами применяется линейная интерполяция, за пределами — крайнее значение с предупреждением. Пример чисел служит тестом алгоритма и не описывает конкретный материал.</p>
   <p>Для тонких металлических плёнок используйте TMM. Модель не учитывает баллистический перенос, нетермализованные носители, изменение оптики, плавление и абляцию. Пики Te и Tl могут приходиться на разные ячейки. Проверьте сетку и длительность охлаждения.</p>
   <a target="_blank" rel="noopener" href="https://doi.org/10.1103/PhysRevB.77.075133">Lin, Zhigilei, Celli · Теплоёмкость электронов и электрон-фононная связь, 2008</a>
   <a target="_blank" rel="noopener" href="https://doi.org/10.1103/PhysRevB.102.155127">Двухтемпературная модель и эксперименты на тонких плёнках золота, 2020</a>
   <h3>Тепло от серии импульсов</h3>
   <p>Оптика плоских слоёв рассчитывается методом матриц переноса. Тепло распространяется по радиусу и глубине между импульсами. На границах слоёв принят идеальный контакт. Плотность, теплоёмкость, теплопроводность и спектр постоянны. Для электронной релаксации используйте отдельный режим двух температур. Фазовые переходы не моделируются.</p>
   <p>Используйте 2–32 одинаковых импульса. Период должен вмещать всю огибающую (6 длительностей по полувысоте для гауссовой). Сравните пиковую температуру на двух сетках и проверьте баланс энергии.</p>
   <a target="_blank" rel="noopener" href="https://pubmed.ncbi.nlm.nih.gov/24921828/">Weber и др. · Heat accumulation during pulsed laser materials processing</a>
   <a target="_blank" rel="noopener" href="https://obnb.uk/p12604558-conduction-of-heat-in-solids">Carslaw и Jaeger · Conduction of Heat in Solids, 1959</a>
   <h3>Монте-Карло · перенос фотонов</h3>
   <p>В плоских слоях длина пробега экспоненциальна. Поглощение μa = 4πk/λ, рассеяние описывает функция Хеньи — Гринстейна. μs в мм⁻¹ задаётся без множителя (1 − g). Положительный g означает преимущественно прямое рассеяние. Значения μs и g вводит исследователь для выбранной длины волны.</p>
   <p>С обеих сторон воздух. Падающий свет направлен по нормали. Используются некогерентные коэффициенты Френеля для вещественного n, без памяти поляризации. Для интерференционных плёнок применяйте TMM. Для нагрева выберите одну температуру или две подсистемы. U — доля историй, не завершившихся за 512 событий.</p>
   <a target="_blank" rel="noopener" href="https://doi.org/10.1016/0169-2607(95)01640-F">Wang, Jacques, Zheng · MCML, 1995</a>
   <a target="_blank" rel="noopener" href="https://doi.org/10.1086/144246">Henyey и Greenstein · Diffuse radiation in the Galaxy, 1941</a>
   <a target="_blank" rel="noopener" href="https://doi.org/10.1007/978-1-4757-4145-2">Robert и Casella · Monte Carlo Statistical Methods, 2004</a>
   <h3>Случайные последовательности</h3>
   <p>Системный генератор получает новые байты от ОС. Для повтора HMAC_DRBG сохраните начальное значение из отчёта. Оно открыто и служит только для моделирования. Статистический разброс проверяйте независимыми сериями и увеличением числа траекторий.</p>
   <a target="_blank" rel="noopener" href="https://doi.org/10.6028/NIST.SP.800-90Ar1">NIST SP 800-90A Rev. 1 · HMAC_DRBG</a>
   <a target="_blank" rel="noopener" href="https://doi.org/10.2307/2276774">Wilson · интервалы для долей, 1927</a>
  </article>`,760)
}

const val=(id,label,x,min,max,step='any')=>`<label>${label}<input required id="ls-${id}" type="number" min="${min}" max="${max}" step="${step}" value="${esc(x)}"></label>`
const read=id=>$('ls-'+id).valueAsNumber
const pct=value=>num(100*value,4)+' %'
const ci=([a,b])=>pct(a)+' – '+pct(b)

function resultView(data,isMC){
 const warnings=data.warnings.map(w=>'<p class="warning">'+esc(w)+'</p>').join('')
 if(data.map&&!isMC)return `${warnings}${fieldSummary(data)}<p>TMM · R ${pct(data.R)} · T ${pct(data.T)} · A ${pct(data.A)}</p>`
 if(isMC)return `${warnings}${fieldSummary(data)}<h3>Исходы · ${num(data.histories)} фотонов · ${num(data.energy_uJ,6)} мкДж</h3>
  ${table(['Исход','Траектории','Доля','95 % · Уилсон'],Object.entries({R:'Отражение',T:'Пропускание',A:'Поглощение',U:'Без исхода'}).map(([k,name])=>[name,data.hits[k],pct(data[k]),ci(data.ci95[k])]))}
  <h3>Энергия по слоям</h3>${table(['Слой','μa, мм⁻¹','A','95 % · Уилсон','мкДж'],data.layers.map(l=>[l.name,num(l.mua_mm,5),pct(l.A),ci(l.ci95),num(l.absorbed_uJ,8)]))}
  ${data.seed?'<label>Начальное значение для повтора<input readonly value="'+esc(data.seed)+'"></label>':''}`
 return `<div class="ls-stats"><strong>${num(data.peak_K,3)} К</strong> при ${num(data.time_ns,3)} нс · поглощено ${num(data.absorbed_uJ,6)} из ${num(data.incident_uJ,6)} мкДж</div>
 <p>В образце ${num(data.retained_uJ,6)} мкДж · отведено ${num(data.removed_uJ,6)} мкДж · невязка ${pct(data.energy_error)}</p>
 <h3>Температура, К · поверхность и максимум по образцу</h3><div id="ls-history"></div>
 ${table(['Слой','Поглощение','Максимум, К','Средняя при пике, К'],data.layers.map(l=>[l.name,pct(l.A),num(l.peak_K,3),num(l.mean_K,3)]))}${warnings}`
}

export function experiment(env,cfg,physics){
 const project=env.getProject(), saved=env.getSettings().experiment||{}
 const layers=project.layers, avg=cfg.mode==='average'
 dialog('Лазер · дополнительные расчёты',`
 <div class="ls-doc">
 <p>${esc(project.name)} · ${esc(cfg.wavelength)} нм · ${esc(cfg.duration)} нс · <span id="ls-device-label">CPU</span></p>
 <form id="ls-form"><fieldset id="ls-options">
 <label>Метод<select id="ls-kind"><option value="photons">Монте-Карло · перенос фотонов</option><option value="convergence">Сходимость · Монте-Карло</option><option value="processing">Нелинейная оптика, плавление и кратер</option><option value="coupled">Связанный 3D · расплав, плазма и излучение</option><option value="pulse_train">Нагрев серией импульсов</option><option value="ttm">Две температуры · оптика TMM</option></select></label>
 <fieldset id="ls-map-settings"><div class="pair">
 ${val('radius','Радиус карты, доли радиуса пучка',saved.mapRadius??3,.25,20)}
 <label id="ls-heat-label">Нагрев по карте<select id="ls-heat"><option value="none">Только карта</option><option value="single">Одна температура</option><option value="two">Электроны и решётка</option></select></label>
 </div><small>Радиус карты отсчитывается от оси пучка. Сетка и время остывания задаются на вкладке «Лазер».</small></fieldset>
 ${processingInputs(layers,saved,cfg.wavelength,val)}
 <fieldset id="ls-convergence">
 <div class="pair">${val('batches','Число независимых серий',saved.batches??8,4,20,1)}
 ${val('tol','Допуск, п. п. · 0 без ранней остановки',saved.tolerance??0,0,100)}</div>
 <small>Число траекторий задаётся на одну серию. После четырёх серий проверяем абсолютную погрешность A и каждой ячейки в долях падающей энергии.</small></fieldset>
 <fieldset id="ls-mc">
 <div class="pair">${val('n','Число траекторий',saved.histories??20000,100,500000,1)}
 <label>Генератор<select id="ls-rng"><option value="system">Системный CSPRNG</option><option value="sha256">HMAC_DRBG · SHA-256</option><option value="sha512">HMAC_DRBG · SHA-512</option></select></label></div>
 <label id="ls-replay">Начальное значение для повтора<input id="ls-seed" placeholder="Пусто — новая серия. Для повтора вставьте 96 знаков из результата." pattern="[0-9a-fA-F]{96}"></label>
 <p>Рассеяние в плоских слоях, без интерференции. Введите измеренные μs и g при ${esc(cfg.wavelength)} нм. Нулевое μs отключает рассеяние.</p>
 ${layers.map((l,i)=>{
  const old=saved.medium?.[i], same=old?.name===l.name&&saved.wavelength===cfg.wavelength
  return `<div class="ls-layer"><b>${i+1}. ${esc(l.name)}</b>${val('s'+i,'μs, мм⁻¹',same?old.mus:0,0,1e7)}${val('g'+i,'Анизотропия g',same?old.g:0,-.999,.999)}</div>`
 }).join('')}
 </fieldset>
 <fieldset id="ls-ttm">
 <h3>Две температуры</h3>
 <p>Задайте раздельные параметры подсистем. Кнопка подставляет условные числа только в пустые поля. Для физического прогноза нужны данные вашего образца.</p>
 <button type="button" id="ls-demo">Заполнить тестовыми числами</button>
 ${layers.map((l,i)=>{
  const v=saved.ttm?.[i]?.name===l.name&&saved.ttm[i].material===JSON.stringify(l.mat)?saved.ttm[i]:{}
  return `<h3>${i+1}. ${esc(l.name)}</h3><div class="pair">
  ${val('ce'+i,'Ce, Дж/(м³·К)',v.ce??'',.001,1e12)}
  ${val('cl'+i,'Cl, Дж/(м³·К)',v.cl??'',.001,1e12)}
  ${val('ke'+i,'κe, Вт/(м·К)',v.ke??'',0,1e7)}
  ${val('kl'+i,'κl, Вт/(м·К)',v.kl??'',0,1e7)}
  ${val('exchange'+i,'G, Вт/(м³·К)',v.g??'',0,1e23)}
  <label>Таблица вместо Ce · T (К) и Ce через пробел<textarea rows="2" id="ls-table${i}" placeholder="Необязательно, одна пара в строке">${esc(v.table)}</textarea></label>
  </div>`
 }).join('')}
 </fieldset>
 <fieldset id="ls-train"><div class="pair">${val('count','Импульсы',saved.pulses??3,2,32,1)}${val('rate','Частота, Гц',avg?cfg.rate:saved.rate??cfg.rate,1e-9,1e15)}</div>
 <p>Пучок и сетка берутся из вкладки «Лазер». Для всех слоёв нужны ρ, cₚ и κ. Время остывания отсчитывается от последнего импульса. ${avg?'Частота задана в параметрах средней мощности.':''}</p></fieldset>
 </fieldset>
 <div class="row"><button class="primary" id="ls-go">Рассчитать</button><button type="button" id="ls-stop" disabled>Остановить</button><span class="push"></span><button type="button" id="ls-save" disabled>Сохранить JSON</button></div>
 </form><p id="ls-status" role="status"></p><div id="ls-result"></div>
 <small>Методы, пределы применимости и публикации доступны в «Библиотеки → Модели лазера».</small></div>`,820)
 const select=$('ls-kind'), rng=$('ls-rng'), form=$('ls-form'), box=$('ls-result'), status=$('ls-status')
 let busy=false
 $('ls-rate').readOnly=avg
 if(saved.generator)rng.value=saved.generator
 if(['pulse_train','ttm','processing','coupled','convergence'].includes(saved.kind))select.value=saved.kind
 if(saved.thermal)$('ls-heat').value=saved.thermal
 $('ls-atom').onclick=()=>{
  if(!$('ls-transitions').value.trim())$('ls-transitions').value='0 50566.414 1 3 27900000 0 0.08'
  reset()
 }
 $('ls-si-lines').onclick=()=>{
  if(!$('ls-lines').value.trim())$('ls-lines').value='288.15771 0.08 800 0\n390.5523 0.07 900 0'
  reset()
 }
 $('ls-synthetic').onclick=()=>{fillProcess(layers);reset()}
 $('ls-demo').onclick=()=>{
  layers.forEach((l,i)=>Object.entries({ce:30000,cl:2000000,ke:30,kl:2,exchange:3e16}).forEach(([k,v])=>{
   const el=$('ls-'+k+i)
   if(!el.value)el.value=v
  }))
  reset()
 }
 function reset(){
  if(busy)return
  const mc=select.value==='photons',analysis=select.value==='convergence',process=['processing','coupled'].includes(select.value)
  $('ls-device-label').textContent=select.value==='coupled'?$('ls-device').value:'CPU'
  toggleEffects()
  $('ls-material').hidden=$('ls-material').disabled=!process
  $('ls-convergence').hidden=$('ls-convergence').disabled=!analysis
  $('ls-mc').hidden=$('ls-mc').disabled=!(mc||analysis)
  const train=select.value==='pulse_train', two=select.value==='ttm'||(mc&&$('ls-heat').value==='two')
  $('ls-train').hidden=$('ls-train').disabled=!train
  $('ls-map-settings').hidden=$('ls-map-settings').disabled=train||process
  $('ls-heat-label').hidden=$('ls-heat').disabled=!mc
  $('ls-ttm').hidden=$('ls-ttm').disabled=!two
  if(two)layers.forEach((_,i)=>{$('ls-ce'+i).required=!$('ls-table'+i).value.trim()})
  $('ls-replay').hidden=$('ls-seed').disabled=rng.value==='system'
  $('pl-line-chart')?._observer?.disconnect()
  $('ls-history')?._observer?.disconnect()
  box.replaceChildren();status.textContent='';$('ls-save').disabled=true
 }
 reset();form.oninput=reset
 $('ls-stop').onclick=()=>env.stopStudy()
 $('dialog').addEventListener('close',()=>{if(busy)env.stopStudy();$('pl-line-chart')?._observer?.disconnect();$('ls-history')?._observer?.disconnect()},{once:true})
 form.onsubmit=async e=>{
  e.preventDefault()
  if(busy)return
  reset()
  const linked=select.value==='coupled', kind=linked?'processing':select.value, mc=['photons','convergence'].includes(kind), laser={...cfg}
  const batches=read('batches'), tolerance=read('tol'), process=readProcess(layers,read), shield=read('shield')
  const medium=layers.map((l,i)=>({name:l.name,mus:read('s'+i),g:read('g'+i)}))
  const histories=read('n'),pulses=read('count'),rate=read('rate'),generator=rng.value
  const thermal=kind==='ttm'?'two':$('ls-heat').value, mapRadius=read('radius')
  const ttm=layers.map((l,i)=>({name:l.name,material:JSON.stringify(l.mat),ce:read('ce'+i),cl:read('cl'+i),ke:read('ke'+i),
   kl:read('kl'+i),g:read('exchange'+i),table:$('ls-table'+i).value.trim()}))
  if(kind==='pulse_train')laser.rate=rate
  const effects=readEffects(read,layers)
  const options=kind==='processing'?{laser,process,shield,effects}:mc?{laser,medium:medium.map(({mus,g})=>({mus,g})),histories,generator,seed:generator==='system'?'':$('ls-seed').value}:kind==='ttm'?{laser}:{laser,physics,pulses}
  if(linked)options.coupled={side:read('side'),epsilon:read('epsilon'),grey:read('grey'),device:$('ls-device').value,adapter:read('adapter')}
  if(linked&&$('ls-volume').checked){
   const bands=$('ls-bands').value.trim().split(/\r?\n/).filter(r=>r.trim()).map(r=>r.trim().split(/\s+/).map(Number))
   options.coupled.volume={nz:read('nzgas'),bands}
   if($('ls-spatial').checked){
    const lines=$('ls-lines').value.trim().split(/\r?\n/).filter(r=>r.trim()).map(r=>r.trim().split(/\s+/).map(Number))
    const spatial=options.coupled.volume.spatial={strength:read('strength'),interval:read('interval'),lines}
    if($('ls-angular').checked){
     const transitions=$('ls-transitions').value.trim().split(/\r?\n/).filter(r=>r.trim()).map(r=>r.trim().split(/\s+/).map(Number))
     spatial.strength=0
     spatial.angular={depth:read('depth'),g:read('phase-g'),parents:read('parents'),threshold:read('threshold'),scatter:read('scatter'),directions:Number($('ls-directions').value),transitions}
     if($('ls-cr').checked)spatial.angular.upsilon=$('ls-upsilon').value.trim().split(/\s+/).filter(Boolean).map(Number)
    }
   }
  }
  if(kind==='convergence')Object.assign(options,{batches,tolerance,mapRadius})
  if(['photons','ttm'].includes(kind))Object.assign(options,{thermal,mapRadius,...(thermal==='two'?{ttm}:thermal==='single'?{physics}:{})})
  env.saveSettings({...cfg,experiment:{kind:select.value,coupled:options.coupled,batches,tolerance,process,shield,effects,thermal:$('ls-heat').value,ttm,mapRadius,generator,medium,histories,pulses,rate,wavelength:cfg.wavelength}})
  busy=true;$('ls-options').disabled=$('ls-go').disabled=true;$('ls-stop').disabled=false
  const update=(p,label)=>status.textContent=label+' · '+Math.round(p)+' %'
  try{
   const data=await env.study(kind,{...project,lo:cfg.wavelength,hi:cfg.wavelength,count:1},options,update)
   if(!form.isConnected||!$('dialog').open)return
   const extended=['convergence','processing'].includes(kind)
   box.innerHTML=extended?results(data):resultView(data,mc)
   if(extended)drawResults(data)
   else if(data.map)renderFields(data)
   else if(!mc)chart($('ls-history'),data.history,['Поверхность','Максимум'],false,null,'нс')
   $('ls-save').disabled=false
   status.textContent='Готово'
   $('ls-go').scrollIntoView({block:'start'})
   $('ls-save').onclick=()=>download(kind+'.json',JSON.stringify({version:'0.1',kind,project,materials:Object.fromEntries(layers.filter(l=>typeof l.mat==='string'&&env.getCustom()[l.mat]).map(l=>[l.mat,env.getCustom()[l.mat]])),options:mc?{...options,seed:data.seed||''}:options,result:data},null,2))
  }catch(err){status.textContent=err.message}
  finally{
   busy=false
   if(form.isConnected){$('ls-options').disabled=$('ls-go').disabled=false;$('ls-stop').disabled=true}
  }
 }
}
