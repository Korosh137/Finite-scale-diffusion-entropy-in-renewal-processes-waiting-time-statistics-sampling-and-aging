function DEA_Renewal_V77(mode)
    % Reproduce the renewal-process DEA experiments and publication figures.
    % Each run starts from new random seeds and writes to a separate output folder.
    if nargin<1,
        mode='full';
    end
    rng('shuffle');
    master=randi(1000000000);
    rng(master,'twister');
    assert(ismember(mode,{'pilot','full'}));
    home=getenv('USERPROFILE');
    if isempty(home),
        home=getenv('HOME');
    end
    dest=fullfile(home,'Downloads');
    if ~isfolder(dest),
        mkdir(dest);
    end
    root=fullfile(dest,sprintf('DEA_Renewal_V77_%s_%s_%d',mode,datestr(now,'yyyymmdd_HHMMSS_FFF'),master));
    assert(~isfolder(root),'Run folder already exists');
    mkdir(root);
    save(fullfile(root,'master_seed.mat'),'master');
    fig=fullfile(root,'Figures');
    if ~isfolder(fig),
        mkdir(fig);
    end
    L=4096;
    if strcmp(mode,'pilot'),
        L=512;
    end
    J=struct('mu',{},'q',{},'family',{},'cut',{});
    theoryCut=250000;
    if strcmp(mode,'pilot'),
        theoryCut=10000;
    end
    for m=[1.6 1.8 1.9],
        for q=[0 1 3 10 30],
            for fam={'zipf','matched'},
                for cut=[Inf theoryCut]
                    J(end+1)=struct('mu',m,'q',q,'family',fam{1},'cut',cut); %#ok<AGROW>
                end,
            end,
        end,
    end

    ages=[0 100 1000 10000];
    if strcmp(mode,'pilot'),
        ages=[0 100 1000];
    end
    ell=unique([0 1 floor(1.2.^(1:ceil(log(L)/log(1.2)))) L]);
    ell=ell(ell<=L);
    ell=ell(:);
    t0=tic;
    total=numel(J)+18;
    done=0;
    wb=[];
    base=0;
    phase=0;
    overallClock=tic;
    lastPhase=-1;
    phaseStart=tic;
    phaseInitial=0;
    try,
        wb=waitbar(0,'V7: Monte Carlo');
    catch,
    end
    cleanup=onCleanup(@()closeBar(wb)); %#ok<NASGU>
    for v=3:4
        dest=fullfile(root,sprintf('sourceV%d',v));
        if ~isfolder(dest),
            mkdir(dest);
        end
        phase=v-3;
        if v==3,
            runStage3(mode,dest,@stageProgress,master);
        else,
            runStage4(mode,dest,@stageProgress,master+100000);
        end
    end
    phase=2;
    T3=readtable(fullfile(root,'sourceV3','summary.csv'),'TextType','string');
    U3=readtable(fullfile(root,'sourceV3','curves.csv'));
    T4=readtable(fullfile(root,'sourceV4','summary.csv'),'TextType','string');
    U4=readtable(fullfile(root,'sourceV4','curves.csv'));
    D4=readtable(fullfile(root,'sourceV4','diagnostics.csv'));
    A=load(fullfile(root,'sourceV4','all_results.mat'),'R','J');
    validateExact();
    tick('Monte Carlo loading and self-test');
    R=cell(numel(J),1);
    pending=1:numel(J);
    base=0;
    show('Starting fresh theory');
    useParallel=false;
    try,
        if license('test','Distrib_Computing_Toolbox'),
            p=gcp('nocreate');
            if isempty(p),
                parpool('local',min(4,feature('numcores')));
            end;
            useParallel=true;
        end,
    catch,
    end
    if useParallel && ~isempty(pending)
        dq=parallel.pool.DataQueue;
        afterEach(dq,@(~)tick('Exact renewal theory'));
        jobs=J(pending);
        ids=pending;
        out=cell(numel(ids),1);
        parfor i=1:numel(ids)
            out{i}=jobRun(jobs(i),ell,ages);
            send(dq,1);
        end
        R(pending)=out;
    else
        for k=pending,
            R{k}=jobRun(J(k),ell,ages);
            tick('Exact renewal theory');
        end
    end
    save(fullfile(root,'theory.mat'),'R','J','ell','ages');
    rows=cell(numel(J),1);
    for k=1:numel(J),
        r=R{k};
        [x,y]=ndgrid(ell,ages);
        rows{k}=table(repmat(k,numel(x),1),x(:),y(:),r.S(:),r.P0(:),r.Mass(:),r.Local(:),'VariableNames',{'Job','Ell','Age','Entropy','Pzero','Mass','LocalDelta'});
    end
    writetable(vertcat(rows{:}),fullfile(root,'theory_curves.csv'));
    writetable(struct2table(J),fullfile(root,'theory_jobs.csv'));
    mainN=5e6;
    mainCut=250000;
    plotNs=[2e5 2e6 2e7];
    if strcmp(mode,'pilot'),
        mainN=2e5;
        mainCut=10000;
        plotNs=[5e4 1e5 2e5];
    end
    % Exact predictions versus V4 event-anchored data, matched at common lags.
    V=cell(numel(J),1);
    for k=1:numel(J),
        j=J(k);
        ids=select(T4,4,j.mu,j.q,mainN,j.cut,j.family,3);
        [x,s,sd,n]=curve(U4,ids,3,'Entropy');
        [ok,ix]=ismember(x,ell);
        x=x(ok);
        s=s(ok);
        sd=sd(ok);
        n=n(ok);
        pred=R{k}.S(ix(ok),1);
        V{k}=table(repmat(k,numel(x),1),x,s,sd,n,pred,s-pred,'VariableNames',{'Job','Ell','MC','SD','ValidN','Theory','Residual'});
    end
    VV=vertcat(V{:});
    VV.SE=VV.SD./sqrt(VV.ValidN);
    VV.SE(VV.ValidN<2)=NaN;
    VV.ResidualOverSE=VV.Residual./VV.SE;
    VV.ResidualOverSE(VV.SE<=0)=NaN;
    writetable(VV,fullfile(root,'theory_vs_MC.csv'));
    tick('Theory export');
    % Main publication figures, using results generated in this execution.
    f=panel(1,2);
    nexttile;
    hold on;
    for m=[1.5 1.7 1.9],
        ids=select(T3,1,m,0,mainN,mainCut,'zipf',4);
        drawCurve(U3,ids,4,'Entropy',sprintf('\\mu=%.1f',m));
    end;
    axesLabel('log_{10} ℓ','S(ℓ)','(a) Entropy');
    nexttile;
    hold on;
    for m=[1.5 1.7 1.9],
        ids=select(T3,1,m,0,mainN,mainCut,'zipf',4);
        drawCurve(U3,ids,4,'LocalDelta',sprintf('\\mu=%.1f',m));
        yline(m-1,':','HandleVisibility','off');
    end;
    axesLabel('log_{10} ℓ','Local \delta','(b) Local slopes');
    exportFig(f,fig,'Fig01_Entropy');
    tick('Figure 1');
    f=panel(1,2);
    for m=[1.6 1.8],
        nexttile;
        hold on;
        for a=1:4,
            drawQ(T3,1,m,mainN,mainCut,'zipf',a,char(64+a));
        end;
        yline(m-1,':','HandleVisibility','off');
        axesLabel('q','\delta',sprintf('\\mu=%.1f',m));
    end;
    exportFig(f,fig,'Fig02_Sampling');
    tick('Figure 2');
    f=panel(1,2);
    for fam={'zipf','matched'},
        nexttile;
        hold on;
        for q=[0 3 10 30],
            j=struct('mu',1.6,'q',q,'family',fam{1},'cut',Inf);
            p=gapPMF(j,4096);
            loglog(1:numel(p),p,'DisplayName',sprintf('q=%g',q));
        end;
        xline(32,':','HandleVisibility','off');
        axesLabel('\tau','P(\tau)',familyName(fam{1}));
        set(gca,'XScale','log','YScale','log');
    end;
    exportFig(f,fig,'Fig03_Distributions');
    tick('Figure 3');
    f=panel(2,3);
    for cut=[Inf mainCut],
        for m=[1.6 1.8 1.9],
            nexttile;
            hold on;
            for fam={'zipf','matched'},
                drawQ(T4,4,m,mainN,cut,fam{1},3,fam{1});
            end;
            yline(m-1,':','HandleVisibility','off');
            axesLabel('q','\delta',sprintf('\\mu=%.1f, cutoff=%g',m,cut));
        end,
    end;
    exportFig(f,fig,'Fig04_MatchedTail');
    tick('Figure 4');
    f=panel(2,2);
    for a=[1 3],
        nexttile;
        hold on;
        for typ=1:3,
            ns=unique(T4.N(T4.Stage==2));
            y=nan(size(ns));
            e=y;
            for i=1:numel(ns),
                cuts=[Inf 10000 floor(.05*ns(i))];
                ids=select(T4,2,1.8,0,ns(i),cuts(typ),'zipf',a);
                z=T4.Delta(ismember(T4.Job,ids)&T4.Method==a);
                y(i)=mean(z,'omitnan');
                e(i)=std(z,'omitnan');
            end;
            names={'Untruncated','Fixed','Proportional'};
            errorbar(ns,y,e,'o-','DisplayName',names{typ});
        end;
        set(gca,'XScale','log');
        axesLabel('N','\delta',sprintf('Method %s',char(64+a)));
    end;
    for a=[1 3],
        nexttile;
        hold on;
        for n=plotNs,
            ids=select(T4,2,1.8,0,n,Inf,'zipf',a);
            drawCurve(U4,ids,a,'LocalDelta',sprintf('N=%g',n));
        end;
        axesLabel('log_{10} ℓ','Local \delta',sprintf('Method %s',char(64+a)));
    end;
    exportFig(f,fig,'Fig05_Convergence');
    tick('Figure 5');
    f=panel(1,2);
    nexttile;
    hold on;
    ids=select(T4,2,1.8,0,mainN,Inf,'zipf',3);
    drawCurve(U4,ids,1,'LocalDelta','Time starts');
    drawCurve(U4,ids,3,'LocalDelta','Event starts');
    if ~isempty(ids),
        x=log10(A.R{ids(1)}.ell);
        v=cell2mat(cellfun(@(r)r.ensembleLocal,A.R(ids),'UniformOutput',false)');
        plot(x,mean(v,2,'omitnan'),'DisplayName','Fresh ensemble');
    end;
    axesLabel('log_{10} ℓ','Local \delta','(a) Monte Carlo');
    nexttile;
    hold on;
    k=findJob(J,1.8,0,'zipf',Inf);
    if ~isempty(k),
        for i=1:numel(ages),
            plot(log10(ell(2:end)),R{k}.Local(2:end,i),'DisplayName',sprintf('Age=%g',ages(i)));
        end,
    end;
    axesLabel('log_{10} ℓ','Local \delta','(b) Exact fixed-age ensemble');
    exportFig(f,fig,'Fig06_Aging');
    tick('Figure 6');
    f=panel(2,2);
    for a=[1 3],
        nexttile;
        hold on;
        ids=select(T4,4,1.8,10,mainN,Inf,'zipf',a);
        drawCurve(U4,ids,a,'Pzero','Zero probability');
        ylim([0 1]);
        axesLabel('log_{10} ℓ','Zero probability',sprintf('Method %s',char(64+a)));
    end;
    for a=[1 3],
        nexttile;
        hold on;
        ids=select(T4,4,1.8,10,mainN,Inf,'zipf',a);
        drawCurve(U4,ids,a,'Entropy','Retained entropy');
        drawCurve(U4,ids,a+1,'Entropy','Conditional entropy');
        axesLabel('log_{10} ℓ','Entropy',sprintf('Method %s',char(64+a)));
    end;
    exportFig(f,fig,'Fig07_ZeroEntropy');
    tick('Figure 7');
    f=panel(1,2);
    for a=[3 7],
        nexttile;
        hold on;
        for q=[0 10],
            mask=T4.Stage==5&T4.Method==a&T4.Q==q;
            ms=unique(T4.Mu(mask));
            y=nan(size(ms));
            e=y;
            for i=1:numel(ms),
                z=T4.Delta(mask&T4.Mu==ms(i));
                y(i)=mean(z,'omitnan');
                e(i)=std(z,'omitnan');
            end;
            errorbar(ms,y,e,'o-','DisplayName',sprintf('q=%g',q));
        end;
        m=linspace(1.2,4,400);
        if a==3,
            y=min(m-1,max(.5,1./(m-1)));
        else,
            y=min(.5,(m-1)/2);
        end;
        plot(m,y,'k--','DisplayName','Asymptotic');
        axesLabel('\mu','\delta',ruleName(a));
    end;
    exportFig(f,fig,'Fig08_DiffusionRules');
    tick('Figure 8');
    f=panel(1,3);
    for m=[1.6 1.8 1.9],
        nexttile;
        hold on;
        for fam={'zipf','matched'},
            for q=[0 10 30],
                k=findJob(J,m,q,fam{1},Inf);
                if isempty(k),
                    continue;
                end;
                plot(log10(ell(2:end)),R{k}.Local(2:end,1),'DisplayName',sprintf('%s q=%g',fam{1},q));
            end,
        end;
        yline(m-1,':','HandleVisibility','off');
        axesLabel('log_{10} ℓ','Local \delta',sprintf('\\mu=%.1f',m));
    end;
    exportFig(f,fig,'Fig09_ExactTheory');
    tick('Figure 9');
    f=panel(1,2);
    for m=[1.6 1.8],
        nexttile;
        hold on;
        for fam={'zipf','matched'},
            k=findJob(J,m,30,fam{1},Inf);
            if isempty(k),
                continue;
            end;
            v=V{k};
            plot(log10(v.Ell),v.MC,'o','MarkerSize',3,'DisplayName',[fam{1} ' MC']);
            plot(log10(v.Ell),v.Theory,'-','DisplayName',[fam{1} ' exact']);
        end;
        axesLabel('log_{10} ℓ','S(ℓ)',sprintf('\\mu=%.1f, q=30',m));
    end;
    exportFig(f,fig,'Fig10_TheoryValidation');
    tick('Figure 10');
    f=panel(1,2);
    nexttile;
    hold on;
    for fam={'zipf','matched'},
        for q=[0 10 30],
            ids=select(T4,4,1.6,q,mainN,Inf,fam{1},3);
            z=D4.TailMLE(ismember(D4.Job,ids));
            h=plot(q,mean(z,'omitnan'),'o','MarkerSize',7,'LineWidth',1.2,'DisplayName',sprintf('%s q=%g',fam{1},q));
            h.MarkerFaceColor=h.Color;
        end,
    end;
    axesLabel('q','Tail MLE','(a) Fixed-cutoff diagnostic');
    xlim([-5 35]);
    xticks(0:10:30);
    nexttile;
    hold on;
    for q=[0 10 30],
        ids=select(T4,4,1.8,q,mainN,Inf,'matched',3);
        [x,y]=curve(U4,ids,3,'LocalDelta');
        med=median(D4.MedianGap(ismember(D4.Job,ids)),'omitnan');
        plot(log10(x/med),y,'DisplayName',sprintf('q=%g',q));
    end;
    axesLabel('log_{10}(ℓ / median gap)','Local \delta','(b) Scale normalization');
    exportFig(f,fig,'Supp01_Diagnostics');
    tick('Supplement');
    runFinalChecks(root,fig,J,R,V,ell,T3,T4,U4,mainN,mode,master);
    tick('Final theory checks');
    runFitRobustness(root,fig,mode,@(msg)show(msg));
    tick('Fit robustness');
    organizePublication(root,fullfile(root,'Publication'),mode);
    tick('Publication figure organization');
    stageProgress(total,total,'V6 stages complete');
    phase=3;
    runV7(root,T4,U4,mode,@(k,n,msg)stageProgress(k,n,msg));
    stageProgress(39,40,'V7 theory complete');
    copyfile([mfilename('fullpath') '.m'],fullfile(root,'DEA_Renewal_V77.m'));
    files=dir(root);
    files={files(~ismember({files.name},{'.','..'})).name};
    zip([root '.zip'],files,root);
    stageProgress(1,1,'ZIP complete');
    fprintf('ZIP: %s\n',[root '.zip']);
    function tick(s),
        done=done+1;
        show(s);
    end
    function show(s),
        stageProgress(done,total,s);
    end
    function stageProgress(k,n,msg)
        weights=[1931 1101 77 40];
        if strcmp(mode,'pilot'),
            weights=[243 197 77 40];
        end
        fraction=(sum(weights(1:phase))+weights(phase+1)*min(1,k/n))/sum(weights);
        elapsed=toc(overallClock);
        if phase~=lastPhase,
            lastPhase=phase;
            phaseStart=tic;
            phaseInitial=k;
        end
        if k>phaseInitial,
            eta=toc(phaseStart)/(k-phaseInitial)*(n-k+sum(weights(phase+2:end)));
        else,
            eta=NaN;
        end
        if ~isfinite(eta),
            etaText='Estimating';
            finishText='Estimating';
        else,
            etaText=char(duration(0,0,eta));
            finishText=datestr(now+eta/86400);
        end
        if ~isempty(wb)&&isscalar(wb)&&isgraphics(wb),
            try,
                waitbar(fraction,wb,sprintf('Stage %d/4 | %.1f%% | %s\nElapsed %s | Approx ETA %s | Finish %s',phase+1,100*fraction,msg,char(duration(0,0,elapsed)),etaText,finishText));
            catch,
            end,
        end
    end
    function b=baseSafe(),
        b=0;
        if exist('base','var'),
            b=base;
        end,
    end
end

function r=jobRun(j,ell,ages)
    r=exactRenewal(j,ell,ages);
end

function p=gapPMF(j,L)
    % Exact finite support or Euler-Maclaurin normalization of infinite tail.
    q=j.q;
    if strcmp(j.family,'matched'),
        q=0;
    end
    x=(1:L)';
    p=(x+q).^(-j.mu);
    p(x>j.cut)=0;
    if isfinite(j.cut),
        z=sum(((1:j.cut)'+q).^(-j.mu));
    else,
        z=sum(((1:100000)'+q).^(-j.mu));
        a=100001+q;
        m=j.mu;
        z=z+a^(1-m)/(m-1)+.5*a^(-m)+m/12*a^(-m-1);
    end
    p=p/z;
    if strcmp(j.family,'matched'),
        b=(1:31)';
        w=b.^(-j.mu).*exp(-j.q./b);
        mass=sum(b.^(-j.mu))/z;
        ix=min(L,31);
        p(1:ix)=mass*w(1:ix)/sum(w);
    end
end

function r=exactRenewal(j,ell,ages)
    % p_k(t)=Pr(S_k<=t<S_{k+1}); discrete convolution, no fitted parameters.
    % Aged ensemble: first forward recurrence distribution from renewal mass.
    L=max(ell);
    A=max(ages);
    p=gapPMF(j,L+A);
    f=[0;p];
    surv=max(0,1-cumsum(f(1:L+1)));
    u=zeros(A+1,1);
    u(1)=1;
    for t=1:A,
        u(t+1)=p(1:t)'*u(t:-1:1);
    end
    H=zeros(L+1,numel(ages));
    for a=1:numel(ages),
        age=ages(a);
        for s=1:L,
            H(s+1,a)=u(1:age+1)'*p(age+s:-1:s);
        end,
    end
    p0=max(0,1-cumsum(H,1));
    r.P0=p0(ell+1,:);
    r.S=ent(r.P0);
    r.Mass=r.P0;
    % Each additional count is convolution of first arrival with fresh p_k.
    nfft=2^nextpow2(2*L+1);
    F=fft(f(1:L+1),nfft);
    HF=fft(H,nfft,1);
    v=surv;
    for k=1:L
        w=real(ifft(fft(v,nfft).*HF,[],1));
        w=max(0,w(1:L+1,:));
        w(1:k,:)=0;
        z=w(ell+1,:);
        r.S=r.S+ent(z);
        r.Mass=r.Mass+z;
        if k==L,
            break;
        end
        v=real(ifft(fft(v,nfft).*F));
        v=max(0,v(1:L+1));
        v(1:k)=0;
        % Remaining mass bounded by probability of at least k fresh renewals at L.
        if max(abs(1-r.Mass(:)))<1e-11,
            break;
        end
    end
    assert(max(abs(r.Mass(:)-1))<1e-7,'Probability mass check failed');
    r.Local=nan(size(r.S));
    x=log10(ell(2:end));
    for a=1:numel(ages),
        for i=1:numel(x),
            ix=max(1,i-3):min(numel(x),i+3);
            if numel(ix)>=3,
                b=polyfit(x(ix),r.S(ix+1,a),1);
                r.Local(i+1,a)=b(1);
            end,
        end,
    end
end

function y=ent(p),
    y=zeros(size(p));
    i=p>0;
    y(i)=-p(i).*log10(p(i));
end

function validateExact()
    j=struct('mu',1.6,'q',0,'family','zipf','cut',Inf);
    r=exactRenewal(j,(0:8)',[0 3]);
    p=gapPMF(j,8);
    assert(abs(r.P0(2,1)-(1-p(1)))<1e-10);
    assert(abs(r.S(2,1)-sum(ent([p(1),1-p(1)])))<1e-10);
    assert(all(abs(r.Mass(:)-1)<1e-8));
end

function ids=select(T,stage,m,q,n,cut,fam,a)
    ids=T.Job(T.Stage==stage & abs(T.Mu-m)<1e-8 & T.Q==q & T.N==n & T.Cutoff==cut & T.Family==string(fam) & T.Method==a);
end

function k=findJob(J,m,q,fam,cut),
    k=find(abs([J.mu]-m)<1e-8 & [J.q]==q & strcmp({J.family},fam) & [J.cut]==cut,1);
end

function [x,y,s,n]=curve(U,ids,a,field)
    W=U(ismember(U.Job,ids)&U.Method==a,:);
    x=unique(W.Ell);
    y=nan(size(x));
    s=y;
    n=zeros(size(x));
    for i=1:numel(x),
        z=W.(field)(W.Ell==x(i));
        z=z(isfinite(z));
        n(i)=numel(z);
        if ~isempty(z),
            y(i)=mean(z);
            s(i)=std(z);
        end,
    end
end

function drawCurve(U,ids,a,field,label)
    [x,y,s]=curve(U,ids,a,field);
    x=log10(x);
    h=plot(x,y,'DisplayName',label);
    ok=isfinite(y)&isfinite(s);
    if nnz(ok)>1,
        fill([x(ok);flipud(x(ok))],[y(ok)-s(ok);flipud(y(ok)+s(ok))],h.Color,'FaceAlpha',.12,'EdgeColor','none','HandleVisibility','off');
    end
end

function drawQ(T,stage,m,n,cut,fam,a,label)
    q=[0 1 3 10 30];
    y=nan(size(q));
    e=y;
    for i=1:numel(q),
        ids=select(T,stage,m,q(i),n,cut,fam,a);
        z=T.Delta(ismember(T.Job,ids)&T.Method==a);
        y(i)=mean(z,'omitnan');
        e(i)=std(z,'omitnan');
    end;
    errorbar(q,y,e,'o-','MarkerSize',4,'DisplayName',label);
end

function f=panel(r,c)
    f=figure('Visible','off','Color','w','Units','pixels','Position',[140 140 max(980,390*c) max(520,350*r)]);
    set(f,'DefaultAxesFontName','Arial','DefaultAxesFontSize',14,'DefaultLineLineWidth',1.6,'DefaultAxesLineWidth',.8);
    tiledlayout(r,c,'TileSpacing','compact','Padding','compact');
end

function axesLabel(x,y,t),
    xlabel(x,'FontSize',16,'Interpreter','tex');
    ylabel(y,'FontSize',16,'Interpreter','tex');
    title(t,'FontSize',14,'FontWeight','normal');
    legend('Location','best','FontSize',10,'Box','off');
    box on;
end

function exportFig(f,folder,name),
    set(findall(f,'Type','text'),'Interpreter','tex');
    set(findall(f,'Type','legend'),'Interpreter','tex','FontSize',11);
    exportgraphics(f,fullfile(folder,[name '.pdf']),'ContentType','vector');
    exportgraphics(f,fullfile(folder,[name '.png']),'Resolution',600);
    exportgraphics(f,fullfile(folder,[name '.jpg']),'Resolution',600);
    savefig(f,fullfile(folder,[name '.fig']));
    close(f);
end

function closeBar(w),
    if ~isempty(w)&&isscalar(w)&&isgraphics(w,'figure'),
        try,
            close(w);
        catch,
        end,
    end,
end

function runStage3(mode,root,report,seedBase)
    % Sampling, cutoff and record-length controls for known renewal events.
    % MATLAB R2020b+; Parallel Computing Toolbox optional.
    if nargin==0,
        mode='full';
    end
    assert(ismember(mode,{'pilot','full'}));
    C.full=strcmp(mode,'full');
    C.seeds=10;
    C.nscale=90;
    C.maxStarts=Inf;
    if ~C.full,
        C.seeds=2;
        C.nscale=45;
        C.maxStarts=100000;
    end
    C.ST=.2;
    C.EN=.8;
    C.fit=[1.3 3];
    C.localHalf=3;
    C.minCount=30;
    if ~isfolder(root),
        mkdir(root);
    end
    figdir=fullfile(root,'Figures');
    if ~isfolder(figdir),
        mkdir(figdir);
    end
    N=5e6;
    Ns=[2e5 5e5 1e6 2e6 5e6 1e7 2e7];
    if ~C.full,
        N=2e5;
        Ns=[5e4 1e5 2e5];
    end
    J=struct('stage',{},'mu',{},'q',{},'N',{},'cut',{},'family',{},'seed',{});
    % Paper and E1 share the same realizations; all four estimators paired.
    for m=1.5:.1:1.9,
        for q=[0 1 3 10 30],
            add(1,m,q,N,floor(.05*N),'zipf');
        end,
    end
    % E2: unbounded, fixed cutoff, and cutoff proportional to N; E3 uses same curves.
    for m=[1.6 1.8 1.9],
        for q=[0 10],
            for n=Ns
                for cut=unique([Inf 10000 floor(.05*n)]),
                    add(2,m,q,n,cut,'zipf');
                end
            end,
        end,
    end
    for cut=[100 1000 100000],
        if ~ismember(cut,[10000 floor(.05*N)]),
            add(2,1.8,0,N,cut,'zipf');
        end,
    end
    % E4: exact common tail, fixed mass below cutoff, redistributed body.
    for m=[1.6 1.8 1.9],
        for q=[0 1 3 10 30],
            add(4,m,q,N,Inf,'matched');
        end,
    end
    % E5: untruncated across theoretical regimes.
    for m=[1.2 1.4 1.6 1.8 1.9 1.95 2.05 2.1 2.2 2.4 2.6 2.8 3.2 3.5 4],
        for q=[0 10],
            add(5,m,q,N,Inf,'zipf');
        end,
    end
    save(fullfile(root,'configuration.mat'),'C','J');
    R=cell(numel(J),1);
    pending=1:numel(J);
    finished=0;
    initial=0;
    t0=tic;
    report(0,numel(J)+1,'Starting fresh Monte Carlo');
    useParallel=false;
    try,
        if license('test','Distrib_Computing_Toolbox'),
            p=gcp('nocreate');
            if isempty(p),
                p=parpool('local',min(4,feature('numcores')));
            end;
            useParallel=true;
        end,
    catch ME,
        warning('%s',ME.message);
    end
    if useParallel
        dq=parallel.pool.DataQueue;
        afterEach(dq,@progress);
        pendingJobs=J(pending);
        pendingIDs=pending;
        pendingResults=cell(numel(pendingIDs),1);
        parfor ii=1:numel(pendingIDs)
            job=pendingJobs(ii);
            k=pendingIDs(ii);
            pendingResults{ii}=runJob_v3(job,C);
            send(dq,job.stage);
        end
        R(pendingIDs)=pendingResults;
    else
        for k=pending,
            R{k}=runJob_v3(J(k),C);
            progress(J(k).stage);
        end
    end
    save(fullfile(root,'all_results.mat'),'R','J','C','-v7.3');
    rows=cell(numel(J)*4,1);
    curves=rows;
    idx=0;
    for k=1:numel(J)
        j=J(k);
        r=R{k};
        for a=1:4
            idx=idx+1;
            rows{idx}=[k j.stage j.mu j.q j.N j.cut j.seed a r.delta(a) r.nev r.f1 r.f3 r.censored r.fractionalDelta(a)]; %#ok<AGROW>
            L=numel(r.ell);
            curves{idx}=[repmat([k a],L,1) r.ell(:) r.S(:,a) r.local(:,a) r.p0(:,a) r.n(:,a)]; %#ok<AGROW>
        end
    end
    T=array2table(vertcat(rows{:}),'VariableNames',{'Job','Stage','Mu','Q','N','Cutoff','Seed','Method','Delta','Events','F1','F3','Censored','FractionalDelta'});
    T.Family=string({J(T.Job).family})';
    writetable(T,fullfile(root,'summary.csv'));
    writetable(array2table(vertcat(curves{:}),'VariableNames',{'Job','Method','Ell','Entropy','LocalDelta','Pzero','Windows'}),fullfile(root,'curves.csv'));
    report(numel(J),numel(J)+1,'Exporting numerical results and figures');
    makeFigures_v3(T,R,figdir,N,Ns);
    report(numel(J)+1,numel(J)+1,'Stage complete');
    function add(stage,m,q,n,cut,family)
        for s=1:C.seeds
            J(end+1)=struct('stage',stage,'mu',m,'q',q,'N',n,'cut',cut,'family',family,'seed',seedBase+numel(J)+1);
        end
    end
    function progress(stage)
        finished=finished+1;
        elapsed=toc(t0);
        eta=elapsed/max(1,finished-initial)*(numel(J)-finished+1);
        msg=sprintf('%.1f%% | stage %d | %d/%d | elapsed %s | remaining %s | finish %s',100*finished/(numel(J)+1),stage,finished,numel(J),char(duration(0,0,elapsed)),char(duration(0,0,eta)),datestr(now+eta/86400));
        report(finished,numel(J)+1,msg);
    end
end

function r=runJob_v3(job,config)
    rng(job.seed,'twister');
    [ev,gaps,censored]=generate_v3(job);
    ll=floor(log(job.N)/log(1.2))-5;
    ell=unique(floor(1.2.^(1:ll)))';
    [r.delta,r.S,r.local,r.p0,r.n,r.fractionalDelta]=MDEAp_v3(ev,job.N,ell,config);
    r.ell=ell;
    r.nev=numel(ev);
    r.f1=mean(gaps==1);
    r.f3=mean(gaps<=3);
    r.censored=censored;
end

function [ev,gaps,censored]=generate_v3(j)
    % Renewal at time zero. Terminal incomplete gap excluded, recorded separately.
    % Exact discrete Zipf via rejection from a floored continuous Pareto proposal.
    % For matched tails, draw the baseline Zipf and redistribute only gaps < 32.
    if isfinite(j.cut)
        x=(1:j.cut)';
        w=(x+j.q).^(-j.mu);
        F=cumsum(w);
        F=F/F(end);
        F(end)=1;
    end
    blocks={};
    t=0;
    done=false;
    while ~done
        if isfinite(j.cut)
            u=rand(8192,1);
            [~,~,g]=histcounts(u,[0;F]);
            g=double(g);
        else
            q=j.q;
            if strcmp(j.family,'matched'),
                q=0;
            end
            g=zipfDraw_v3(j.mu,q,8192,j.N);
            if strcmp(j.family,'matched')
                mask=g<32;
                w=(1:31)'.^(-j.mu);
                w=w.*exp(-j.q./(1:31)');
                Fm=cumsum(w)/sum(w);
                Fm(end)=1;
                [~,~,gg]=histcounts(rand(sum(mask),1),[0;Fm]);
                g(mask)=gg;
            end
        end
        g=g(:);
        tt=t+cumsum(g);
        idx=find(tt>j.N,1);
        if isempty(idx),
            blocks{end+1}=g;
            t=tt(end);
        else,
            blocks{end+1}=g(1:idx-1);
            done=true;
        end %#ok<AGROW>
    end
    gaps=vertcat(blocks{:});
    ev=cumsum(gaps);
    censored=j.N-sum(gaps);
end

function g=zipfDraw_v3(mu,q,n,N)
    % Proposal X=floor((1+q)*U^(-1/(mu-1))-q).
    % Ratio target/proposal <= (2+q)^mu/(1+q) for the unnormalized
    % proposal integral; use stable acceptance ratio based on integral.
    g=zeros(n,1);
    k=0;
    while k<n
        u=rand(max(1024,n-k),1);
        z=log(1+q)-log(u)/(mu-1);
        x=floor(exp(min(z,log(realmax)-2))-q);
        x=max(x,1);
        a=x+q;
        integralRatio=a.*(-expm1((1-mu).*log1p(1./a)))/(mu-1);
        % integralRatio = integral_a^(a+1) t^-mu dt / a^-mu.
        % Lower bound (a/(a+1))^mu >= ((1+q)/(2+q))^mu.
        accept=rand(size(x))<=min(1,((1+q)/(2+q))^mu./integralRatio);
        y=x(accept);
        take=min(numel(y),n-k);
        g(k+1:k+take)=min(y(1:take),N+1);
        k=k+take;
    end
end

function makeFigures_v3(T,R,folder,N,Ns)
    % Diagnostic plots: means and standard deviations across realizations.
    for whichFig=1:2
        f=newFig_v3();
        hold on;
        if whichFig==1,
            ms=1.8;
            name='running_delta_mu18';
        else,
            ms=[1.5 1.7 1.9];
            name='running_delta_overlay';
        end
        for m=ms
            ids=T.Job(T.Stage==1 & abs(T.Mu-m)<1e-8 & T.Q==0 & T.Method==4);
            plotCurve_v3(R,ids,4,sprintf('mu=%.1f',m));
            yline(m-1,'--','HandleVisibility','off');
        end
        xlabel('log_{10} l');
        ylabel('Local delta');
        legend('Location','best');
        saveFig_v3(f,folder,name);
    end
    f=newFig_v3();
    tiledlayout(1,2);
    for panel=1:2,
        nexttile;
        hold on;
        for m=[1.6 1.8]
            x=[];
            y=[];
            e=[];
            for q=[0 1 3 10 30],
                z=T(T.Stage==1 & abs(T.Mu-m)<1e-8 & T.Q==q & T.Method==4,:);
                if panel==1,
                    x(end+1)=q;
                else,
                    x(end+1)=mean(z.F1,'omitnan');
                end;
                y(end+1)=mean(z.Delta,'omitnan');
                e(end+1)=std(z.Delta,'omitnan');
            end
            errorbar(x,y,e,'o-','DisplayName',sprintf('mu=%.1f',m));
            yline(m-1,'--','HandleVisibility','off');
        end
        if panel==1,
            xlabel('q');
        else,
            xlabel('P(gap=1), observed');
        end;
        ylabel('Plateau delta');
        legend('Location','best');
    end;
    saveFig_v3(f,folder,'delta_vs_smallk');
    for stage=[1 4 5]
        f=newFig_v3();
        hold on;
        for a=1:4
            if stage==5,
                xx=unique(T.Mu(T.Stage==stage));
            else,
                xx=[0 1 3 10 30];
            end
            y=nan(size(xx));
            e=y;
            for i=1:numel(xx)
                mask=T.Stage==stage & T.Method==a;
                if stage==5,
                    mask=mask & abs(T.Mu-xx(i))<1e-8 & T.Q==0;
                else,
                    mask=mask & abs(T.Mu-1.8)<1e-8 & T.Q==xx(i);
                end
                y(i)=mean(T.Delta(mask),'omitnan');
                e(i)=std(T.Delta(mask),'omitnan');
            end
            errorbar(xx,y,e,'o-','DisplayName',char(64+a));
        end
        if stage==5,
            xlabel('mu');
        else,
            xlabel('q');
        end;
        ylabel('Plateau delta');
        legend('Location','best');
        saveFig_v3(f,folder,sprintf('Experiment_%d',stage));
    end
    f=newFig_v3();
    hold on;
    for n=Ns
        ids=T.Job(T.Stage==2 & abs(T.Mu-1.8)<1e-8 & T.Q==0 & T.N==n & isinf(T.Cutoff) & T.Method==4);
        if ~isempty(ids),
            plotCurve_v3(R,ids,4,sprintf('N=%g',n));
        end
    end;
    yline(.8,'--');
    xlabel('log_{10} l');
    ylabel('Local delta');
    legend('Location','best');
    saveFig_v3(f,folder,'Experiment_3_convergence');
    f=newFig_v3();
    hold on;
    for typ=1:3
        y=nan(size(Ns));
        e=y;
        for i=1:numel(Ns),
            n=Ns(i);
            cuts=[Inf 10000 floor(.05*n)];
            mask=T.Stage==2 & abs(T.Mu-1.8)<1e-8 & T.Q==0 & T.N==n & T.Cutoff==cuts(typ) & T.Method==4;
            y(i)=mean(T.Delta(mask),'omitnan');
            e(i)=std(T.Delta(mask),'omitnan');
        end
        names={'Untruncated','Fixed cutoff','Proportional cutoff'};
        errorbar(Ns,y,e,'o-','DisplayName',names{typ});
    end;
    set(gca,'XScale','log');
    xlabel('N');
    ylabel('Plateau delta');
    legend('Location','best');
    saveFig_v3(f,folder,'Experiment_2_truncation');
    f=newFig_v3();
    hold on;
    for a=1:4
        ids=T.Job(T.Stage==1 & abs(T.Mu-1.8)<1e-8 & T.Q==10 & T.Method==a);
        plotCurve_v3(R,ids,a,char(64+a));
    end;
    xlabel('log_{10} l');
    ylabel('Local delta');
    legend('Location','best');
    saveFig_v3(f,folder,'Experiment_1_local_slopes');
end

function plotCurve_v3(R,ids,a,label)
    x=log10(R{ids(1)}.ell);
    v=nan(numel(x),numel(ids));
    for i=1:numel(ids),
        v(:,i)=R{ids(i)}.local(:,a);
    end
    m=mean(v,2,'omitnan');
    s=std(v,0,2,'omitnan');
    ok=isfinite(m)&isfinite(s);
    h=plot(x,m,'LineWidth',1.6,'DisplayName',label);
    if any(ok),
        fill([x(ok);flipud(x(ok))],[m(ok)-s(ok);flipud(m(ok)+s(ok))],h.Color,'FaceAlpha',.15,'EdgeColor','none','HandleVisibility','off');
    end
end

function f=newFig_v3(),
    f=figure('Visible','off','Color','w','Position',[140 140 980 520]);
    set(f,'DefaultAxesFontName','Arial','DefaultAxesFontSize',14,'DefaultLineLineWidth',1.6);
end

function saveFig_v3(f,folder,name),
    exportFig(f,folder,name);
end

function [delta,S,local,p0,nUsed,fractionalDelta]=MDEAp_v3(events,N,ell,C)
    % Direct event-index DEA, base-10 entropy and base-10 scale.
    % Window convention: displacement counts events in (t,t+l].
    % A/B all starts; C/D genuine event starts, excluding initialization.
    % Adapted from MDEAcorrected.m: integer displacement histograms,
    % base-10 entropy, valid endpoint inclusion, legitimate zeros retained in C.
    % Time origin is 0; N is the last observed time (N+1 trajectory samples).
    % A/C retain zero; B/D condition on nonzero. No stripes or detection.
    events=double(events(:));
    assert(all(isfinite(events) & events==floor(events) & events>=1 & events<=N) && all(diff(events)>0),'Invalid event indices');
    Y=zeros(N+1,1);
    Y(1)=1;
    Y(events+1)=1;
    Y=cumsum(Y);
    L=numel(ell);
    S=nan(L,4);
    local=S;
    p0=S;
    nUsed=zeros(L,4);
    for i=1:L
        l=ell(i);
        maxStart=N-l;
        for a=1:2
            if a==1,
                t=(0:maxStart)';
            else,
                t=events(events<=maxStart);
            end
            if numel(t)>C.maxStarts,
                t=t(round(linspace(1,numel(t),C.maxStarts)));
            end
            d=double(Y(t+l+1)-Y(t+1));
            if isempty(d),
                continue;
            end
            edges=(min(d)-0.5):(max(d)+0.5);
            h=histcounts(d,edges);
            z=sum(d==0);
            total=sum(h);
            cols=2*a-1:2*a;
            p0(i,cols)=z/total;
            nUsed(i,cols)=[total total-z];
            for b=1:2
                hh=h;
                if b==2 && min(d)==0,
                    hh=hh(2:end);
                end;
                hh=hh(hh>0);
                nn=sum(hh);
                if nn>=C.minCount,
                    p=hh/nn;
                    S(i,cols(b))=-sum(p.*log10(p));
                end
            end
        end
    end
    x=log10(ell);
    delta=nan(1,4);
    fractionalDelta=nan(1,4);
    % Original fractional-index fit uses repeated small integer lags. Restore
    % their multiplicity for this diagnostic; local slopes use unique lags.
    raw=floor(1.2.^(1:(floor(log(N)/log(1.2))-5)));
    [~,map]=ismember(raw,ell);
    first=max(1,round(C.ST*numel(raw)));
    last=min(numel(raw),round(C.EN*numel(raw)));
    for a=1:4
        ix=map(first:last);
        ix=ix(ix>0);
        ix=ix(isfinite(S(ix,a)));
        if numel(unique(ix))>=2,
            pp=polyfit(x(ix),S(ix,a),1);
            fractionalDelta(a)=pp(1);
        end
        for i=1:L
            ix=max(1,i-C.localHalf):min(L,i+C.localHalf);
            ix=ix(isfinite(S(ix,a)));
            if numel(ix)>=3,
                p=polyfit(x(ix),S(ix,a),1);
                local(i,a)=p(1);
            end
        end
        ix=x>=C.fit(1)&x<=C.fit(2)&isfinite(local(:,a));
        if sum(ix)>=3,
            delta(a)=mean(local(ix,a));
        end
    end
end

function runStage4(mode,root,report,seedBase)
    % Matched-tail controls, aging and comparison of diffusion rules.
    % MATLAB R2020b+; Parallel Computing Toolbox optional.
    if nargin==0,
        mode='full';
    end
    assert(ismember(mode,{'pilot','full'}));
    C.full=strcmp(mode,'full');
    C.seeds=10;
    C.nscale=90;
    C.maxStarts=Inf;
    if ~C.full,
        C.seeds=2;
        C.nscale=45;
        C.maxStarts=100000;
    end
    C.version=4;
    C.ensemble=10000;
    if ~C.full,
        C.ensemble=500;
    end
    C.ST=.2;
    C.EN=.8;
    C.fit=[1.3 3];
    C.localHalf=3;
    C.minCount=30;
    if ~isfolder(root),
        mkdir(root);
    end
    figdir=fullfile(root,'Figures');
    if ~isfolder(figdir),
        mkdir(figdir);
    end
    N=5e6;
    Ns=[2e5 5e5 1e6 2e6 5e6 1e7 2e7];
    if ~C.full,
        N=2e5;
        Ns=[5e4 1e5 2e5];
    end
    J=struct('stage',{},'mu',{},'q',{},'N',{},'cut',{},'family',{},'seed',{});
    % Compare both waiting-time families under the same cutoff conditions.
    for m=[1.6 1.8 1.9],
        for q=[0 1 3 10 30],
            for cut=[Inf floor(.05*N)]
                for fam={'zipf','matched'},
                    add(4,m,q,N,cut,fam{1});
                end
            end,
        end,
    end
    % Aging and scale convergence, including fixed-cutoff controls.
    for n=Ns,
        for cut=unique([Inf 10000 floor(.05*n)]),
            add(2,1.8,0,n,cut,'zipf');
        end,
    end
    % Extended regime comparison.
    for m=[1.2 1.4 1.6 1.8 1.9 1.95 2.05 2.1 2.2 2.4 2.6 2.8 3.2 3.5 4],
        for q=[0 10],
            add(5,m,q,N,Inf,'zipf');
        end,
    end
    validateEstimator_v4(C);
    save(fullfile(root,'configuration.mat'),'C','J');
    R=cell(numel(J),1);
    pending=1:numel(J);
    finished=0;
    initial=0;
    t0=tic;
    report(0,numel(J)+1,'Starting fresh Monte Carlo');
    useParallel=false;
    try,
        if license('test','Distrib_Computing_Toolbox'),
            p=gcp('nocreate');
            if isempty(p),
                p=parpool('local',min(4,feature('numcores')));
            end;
            useParallel=true;
        end,
    catch ME,
        warning('%s',ME.message);
    end
    if useParallel
        dq=parallel.pool.DataQueue;
        afterEach(dq,@progress);
        pendingJobs=J(pending);
        pendingIDs=pending;
        pendingResults=cell(numel(pendingIDs),1);
        parfor ii=1:numel(pendingIDs)
            job=pendingJobs(ii);
            k=pendingIDs(ii);
            pendingResults{ii}=runJob_v4(job,C);
            send(dq,job.stage);
        end
        R(pendingIDs)=pendingResults;
    else
        for k=pending,
            R{k}=runJob_v4(J(k),C);
            progress(J(k).stage);
        end
    end
    save(fullfile(root,'all_results.mat'),'R','J','C','-v7.3');
    rows=cell(numel(J)*8,1);
    curves=rows;
    idx=0;
    diagnostics=zeros(numel(J),10);
    for k=1:numel(J)
        j=J(k);
        r=R{k};
        diagnostics(k,:)=[k r.mle r.tailN r.tailKS r.median r.tailMass r.tailError r.entropyIdentity r.ensembleN r.ensembleDelta];
        for a=1:8
            idx=idx+1;
            rows{idx}=[k j.stage j.mu j.q j.N j.cut j.seed a r.delta(a) r.nev r.f1 r.f3 r.censored r.fractionalDelta(a)];
            L=numel(r.ell);
            curves{idx}=[repmat([k a],L,1) r.ell(:) r.S(:,a) r.local(:,a) r.p0(:,a) r.n(:,a)];
        end
    end
    T=array2table(vertcat(rows{:}),'VariableNames',{'Job','Stage','Mu','Q','N','Cutoff','Seed','Method','Delta','Events','F1','F3','Censored','FractionalDelta'});
    T.Family=string({J(T.Job).family})';
    writetable(T,fullfile(root,'summary.csv'));
    writetable(array2table(vertcat(curves{:}),'VariableNames',{'Job','Method','Ell','Entropy','LocalDelta','Pzero','Windows'}),fullfile(root,'curves.csv'));
    report(numel(J),numel(J)+1,'Exporting numerical results and figures');
    writetable(array2table(diagnostics,'VariableNames',{'Job','TailMLE','TailN','TailKS','MedianGap','ModelTailMass','MatchedTailError','EntropyIdentityError','EnsembleN','EnsembleDelta'}),fullfile(root,'diagnostics.csv'));
    makeV4Figures_v4(T,R,figdir,N,Ns);
    report(numel(J)+1,numel(J)+1,'Stage complete');
    function add(stage,m,q,n,cut,family)
        for s=1:C.seeds
            J(end+1)=struct('stage',stage,'mu',m,'q',q,'N',n,'cut',cut,'family',family,'seed',seedBase+numel(J)+1);
        end
    end
    function progress(stage)
        finished=finished+1;
        elapsed=toc(t0);
        eta=elapsed/max(1,finished-initial)*(numel(J)-finished+1);
        msg=sprintf('%.1f%% | stage %d | %d/%d | elapsed %s | remaining %s | finish %s',100*finished/(numel(J)+1),stage,finished,numel(J),char(duration(0,0,elapsed)),char(duration(0,0,eta)),datestr(now+eta/86400));
        report(finished,numel(J)+1,msg);
    end
end

function r=runJob_v4(job,config)
    rng(job.seed,'twister');
    [ev,gaps,censored]=generate_v4(job);
    ll=floor(log(job.N)/log(1.2))-5;
    ell=unique(floor(1.2.^(1:ll)))';
    [r.delta,r.S,r.local,r.p0,r.n,r.fractionalDelta]=MDEAp(ev,job.N,ell,config,1);
    [d,S,L,P,W,F]=MDEAp(ev,job.N,ell,config,-1);
    r.delta=[r.delta d];
    r.S=[r.S S];
    r.local=[r.local L];
    r.p0=[r.p0 P];
    r.n=[r.n W];
    r.fractionalDelta=[r.fractionalDelta F];
    r.median=median(gaps);
    [r.mle,r.tailN,r.tailKS]=tailFit_v4(gaps,job.cut);
    [r.tailMass,r.tailError]=tailCheck_v4(job);
    p=r.p0(:,3);
    h=zeros(size(p));
    ix=p>0&p<1;
    h(ix)=-p(ix).*log10(p(ix))-(1-p(ix)).*log10(1-p(ix));
    e=abs(r.S(:,3)-h-(1-p).*r.S(:,4));
    r.entropyIdentity=max([0;e(isfinite(e))]);
    r.ensembleN=0;
    r.ensembleDelta=NaN;
    r.ensembleS=nan(size(ell));
    r.ensembleLocal=r.ensembleS;
    % Independent fresh-renewal ensemble, restricted to tractable lags.
    if job.stage==2 && isinf(job.cut) && job.q==0
        [r.ensembleS,r.ensembleLocal,r.ensembleDelta]=ensembleDEA_v4(job,ell,config);
        r.ensembleN=config.ensemble;
    end
    r.ell=ell;
    r.nev=numel(ev);
    r.f1=mean(gaps==1);
    r.f3=mean(gaps<=3);
    r.censored=censored;
end

function [ev,gaps,censored]=generate_v4(j)
    % Renewal at time zero. Terminal incomplete gap excluded, recorded separately.
    % Exact discrete Zipf via rejection from a floored continuous Pareto proposal.
    % For matched tails, draw the baseline Zipf and redistribute only gaps < 32.
    blocks={};
    t=0;
    done=false;
    while ~done
        g=drawGaps_v4(j,8192);
        g=g(:);
        tt=t+cumsum(g);
        idx=find(tt>j.N,1);
        if isempty(idx),
            blocks{end+1}=g;
            t=tt(end);
        else,
            blocks{end+1}=g(1:idx-1);
            done=true;
        end %#ok<AGROW>
    end
    gaps=vertcat(blocks{:});
    ev=cumsum(gaps);
    censored=j.N-sum(gaps);
end

function g=drawGaps_v4(j,n)
    persistent key F
    q=j.q;
    if strcmp(j.family,'matched'),
        q=0;
    end
    if isfinite(j.cut)
        k=[j.mu q j.cut];
        if isempty(key)||~isequal(key,k),
            x=(1:j.cut)';
            F=cumsum((x+q).^(-j.mu));
            F=F/F(end);
            F(end)=1;
            key=k;
        end
        [~,~,g]=histcounts(rand(n,1),[0;F]);
        g=double(g);
    else,
        g=zipfDraw_v4(j.mu,q,n,j.N);
    end
    if strcmp(j.family,'matched')
        b=(1:min(31,j.cut))';
        w=b.^(-j.mu).*exp(-j.q./b);
        G=cumsum(w)/sum(w);
        G(end)=1;
        mask=g<32;
        [~,~,gg]=histcounts(rand(sum(mask),1),[0;G]);
        g(mask)=gg;
    end
    g=g(:);
end

function g=zipfDraw_v4(mu,q,n,N)
    % Proposal X=floor((1+q)*U^(-1/(mu-1))-q).
    % Ratio target/proposal <= (2+q)^mu/(1+q) for the unnormalized
    % proposal integral; use stable acceptance ratio based on integral.
    g=zeros(n,1);
    k=0;
    while k<n
        u=rand(max(1024,n-k),1);
        z=log(1+q)-log(u)/(mu-1);
        x=floor(exp(min(z,log(realmax)-2))-q);
        x=max(x,1);
        a=x+q;
        integralRatio=a.*(-expm1((1-mu).*log1p(1./a)))/(mu-1);
        % integralRatio = integral_a^(a+1) t^-mu dt / a^-mu.
        % Lower bound (a/(a+1))^mu >= ((1+q)/(2+q))^mu.
        accept=rand(size(x))<=min(1,((1+q)/(2+q))^mu./integralRatio);
        y=x(accept);
        take=min(numel(y),n-k);
        g(k+1:k+take)=min(y(1:take),N+1);
        k=k+take;
    end
end

function makeV4Figures_v4(T,R,folder,N,Ns)
    for m=[1.6 1.8 1.9]
        f=newFig_v4();
        tiledlayout(2,2);
        for a=1:4,
            nexttile;
            hold on;
            for fam=["zipf" "matched"],
                for cut=[Inf floor(.05*N)]
                    xx=[0 1 3 10 30];
                    y=nan(size(xx));
                    e=y;
                    for i=1:numel(xx),
                        z=T.Delta(T.Stage==4 & abs(T.Mu-m)<1e-8 & T.Q==xx(i) & T.Method==a & T.Family==fam & T.Cutoff==cut);
                        y(i)=mean(z,'omitnan');
                        e(i)=std(z,'omitnan');
                    end
                    errorbar(xx,y,e,'o-','DisplayName',sprintf('%s cut=%g',char(fam),cut));
                end,
            end;
            yline(m-1,'--','HandleVisibility','off');
            title(char(64+a));
            xlabel('q');
            ylabel('delta');
            legend('Location','best');
        end
        saveFig_v4(f,folder,sprintf('MatchedTail_mu_%g',m));
    end
    f=newFig_v4();
    tiledlayout(1,2);
    for a=[1 3],
        nexttile;
        hold on;
        for n=Ns
            ids=T.Job(T.Stage==2 & T.N==n & isinf(T.Cutoff) & T.Method==a);
            if ~isempty(ids),
                plotCurve_v4(R,ids,a,sprintf('N=%g',n));
            end
        end;
        yline(.8,'--');
        xlabel('log10 lag');
        ylabel('local delta');
        title(char(64+a));
        legend('Location','best');
    end;
    saveFig_v4(f,folder,'Aging_convergence');
    f=newFig_v4();
    hold on;
    ids=T.Job(T.Stage==2 & T.N==N & isinf(T.Cutoff) & T.Method==3);
    plotCurve_v4(R,ids,3,'Event anchored');
    plotCurve_v4(R,ids,1,'Time anchored');
    x=log10(R{ids(1)}.ell);
    v=cell2mat(cellfun(@(r)r.ensembleLocal,R(ids),'UniformOutput',false)');
    plot(x,mean(v,2,'omitnan'),'LineWidth',2,'DisplayName','Fresh ensemble');
    xlabel('log10 lag');
    ylabel('local delta');
    legend('Location','best');
    saveFig_v4(f,folder,'Ensemble_comparison');
    f=newFig_v4();
    tiledlayout(1,2);
    for rule=1:2,
        nexttile;
        hold on;
        for q=[0 10],
            xx=unique(T.Mu(T.Stage==5));
            y=nan(size(xx));
            e=y;
            for i=1:numel(xx),
                z=T.Delta(T.Stage==5 & T.Mu==xx(i) & T.Q==q & T.Method==3+4*(rule-1));
                y(i)=mean(z,'omitnan');
                e(i)=std(z,'omitnan');
            end;
            errorbar(xx,y,e,'o-','DisplayName',sprintf('q=%g',q));
        end;
        xlabel('mu');
        ylabel('delta');
        legend('Location','best');
    end;
    saveFig_v4(f,folder,'Extended_mu_count_jump');
    f=newFig_v4();
    hold on;
    for q=[0 1 3 10 30],
        ids=T.Job(T.Stage==4 & T.Mu==1.8 & T.Q==q & T.Family=="matched" & isinf(T.Cutoff) & T.Method==3);
        if isempty(ids),
            continue;
        end;
        x=log10(R{ids(1)}.ell);
        v=cell2mat(cellfun(@(r)r.local(:,3),R(ids),'UniformOutput',false)');
        med=median(cellfun(@(r)r.median,R(ids)),'omitnan');
        plot(x-log10(med),mean(v,2,'omitnan'),'DisplayName',sprintf('q=%g',q));
    end;
    xlabel('log10(lag / median gap)');
    ylabel('local delta');
    legend('Location','best');
    saveFig_v4(f,folder,'Median_normalized_scale');
end

function [m,n,D]=tailFit_v4(g,cut)
    % Fixed cutoff diagnostic, not CSN cutoff optimization. Complete gaps only.
    a=32;
    g=g(g>=a);
    n=numel(g);
    m=NaN;
    D=NaN;
    if n<30,
        return;
    end
    % Discrete power law with exact finite normalization or Euler-Maclaurin tail.
    b=min(cut,max(10000,max(g)));
    x=(a:min(b,100000))';
    Z=@(p) sum(x.^(-p))+tailSum_v4(p,x(end)+1,cut);
    m=fminbnd(@(p)n*log(Z(p))+p*sum(log(g)),1.001,6);
    % KS on a bounded set of empirical quantiles, evaluating model survival.
    g=sort(g);
    ii=unique(round(linspace(1,n,min(n,200))));
    v=g(ii);
    F=1-arrayfun(@(t)tailSum_v4(m,t+1,cut),v)/Z(m);
    D=max(abs(ii(:)/n-F(:)));
end

function z=tailSum_v4(p,a,b)
    if a>b,
        z=0;
        return;
    end
    % Exact small prefix then Euler-Maclaurin remainder.
    k=min(b,max(a-1,1000));
    z=sum((a:k).^(-p));
    a=k+1;
    if a>b,
        return;
    end
    f=@(t)t.^(1-p)/(p-1)+.5*t.^(-p)+p/12*t.^(-p-1)-p*(p+1)*(p+2)/720*t.^(-p-3);
    z=z+f(a)-f(b+1);
end

function [mass,err]=tailCheck_v4(j)
    q=j.q;
    if strcmp(j.family,'matched'),
        q=0;
    end
    mass=tailSum_v4(j.mu,32+q,j.cut+q)/tailSum_v4(j.mu,1+q,j.cut+q);
    err=NaN;
    if strcmp(j.family,'matched'),
        b=(1:min(31,j.cut))';
        w=b.^(-j.mu).*exp(-j.q./b);
        err=abs(sum(w/sum(w))*(1-mass)+mass-1);
    end
end

function [S,L,d]=ensembleDEA_v4(j,ell,C)
    % Independent renewal paths from a renewal at zero; exact counts at lags <=1000.
    ix=find(ell<=1000);
    S=nan(size(ell));
    L=S;
    d=NaN;
    if isempty(ix),
        return;
    end
    counts=zeros(C.ensemble,numel(ix));
    active=(1:C.ensemble)';
    t=zeros(C.ensemble,1);
    h=ell(ix)';
    while ~isempty(active)
        t(active)=t(active)+drawGaps_v4(j,numel(active));
        keep=t(active)<=h(end);
        active=active(keep);
        if isempty(active),
            break;
        end
        counts(active,:)=counts(active,:)+(t(active)<=h);
    end
    for k=1:numel(ix),
        v=counts(:,k);
        p=accumarray(v+1,1);
        p=p(p>0)/numel(v);
        S(ix(k))=-sum(p.*log10(p));
    end
    x=log10(ell);
    for k=ix(:)',
        ii=max(1,k-C.localHalf):min(numel(ell),k+C.localHalf);
        ii=ii(isfinite(S(ii)));
        if numel(ii)>=3,
            p=polyfit(x(ii),S(ii),1);
            L(k)=p(1);
        end,
    end
    v=L(x>=C.fit(1)&x<=C.fit(2));
    d=mean(v,'omitnan');
end

function validateEstimator_v4(C)
    % Independent brute-force reference for supplied counting-rule entropy core.
    N=100;
    ev=[2 3 10 25 26 70 90]';
    ell=[1 2 5 10 20]';
    C.minCount=1;
    C.maxStarts=Inf;
    [~,S]=MDEAp(ev,N,ell,C,1);
    for i=1:numel(ell),
        t=ev(ev+ell(i)<=N);
        v=arrayfun(@(a)sum(ev>a & ev<=a+ell(i)),t);
        p=accumarray(v+1,1);
        p=p(p>0)/numel(v);
        assert(abs(S(i,3)+sum(p.*log10(p)))<1e-12,'Reference entropy mismatch');
    end
end

function plotCurve_v4(R,ids,a,label)
    x=log10(R{ids(1)}.ell);
    v=nan(numel(x),numel(ids));
    for i=1:numel(ids),
        v(:,i)=R{ids(i)}.local(:,a);
    end
    m=mean(v,2,'omitnan');
    s=std(v,0,2,'omitnan');
    ok=isfinite(m)&isfinite(s);
    h=plot(x,m,'LineWidth',1.6,'DisplayName',label);
    if any(ok),
        fill([x(ok);flipud(x(ok))],[m(ok)-s(ok);flipud(m(ok)+s(ok))],h.Color,'FaceAlpha',.15,'EdgeColor','none','HandleVisibility','off');
    end
end

function f=newFig_v4(),
    f=figure('Visible','off','Color','w','Position',[140 140 980 520]);
    set(f,'DefaultAxesFontName','Arial','DefaultAxesFontSize',14,'DefaultLineLineWidth',1.6);
end

function saveFig_v4(f,folder,name),
    exportFig(f,folder,name);
end

function t=ruleName(a)
    if a==3,
        t='Counting';
    else,
        t='Symmetric jumps';
    end
end

function t=familyName(a)
    if strcmp(a,'zipf'),
        t='Zipf–Mandelbrot';
    else,
        t='Matched tail';
    end
end

function runFinalChecks(root,fig,J,R,V,ell,T3,T4,U4,N,mode,master)
    folder=fullfile(root,'FinalChecks');
    if ~isfolder(folder),
        mkdir(folder);
    end
    L=1000;
    if strcmp(mode,'pilot'),
        L=128;
    end
    x=unique([1 floor(1.2.^(1:ceil(log(L)/log(1.2)))) L])';
    x=x(x<=L);
    fit=x>=20 & x<=1000 & ismember(x,primaryGrid(L));
    % Independent direct convolution benchmarks, including full count PMFs.
    B=32;
    f=zeros(B,1);
    f(3)=1;
    [~,~,P]=responsePMF(f,zeros(B,1),B);
    target=zeros(size(P));
    for t=0:B,
        target(t+1,floor(t/3)+1)=1;
    end
    err1=max(abs(P(:)-target(:)));
    p=.27;
    f=p*(1-p).^((0:B-1)');
    [~,~,P]=responsePMF(f,zeros(B,1),B);
    target=zeros(size(P));
    for t=0:B,
        for k=0:t,
            target(t+1,k+1)=nchoosek(t,k)*p^k*(1-p)^(t-k);
        end,
    end
    err2=max(abs(P(:)-target(:)));
    f=zeros(B,1);
    f(1)=.4;
    f(2)=.6;
    [~,~,P]=responsePMF(f,zeros(B,1),B);
    target=zeros(size(P));
    for t=0:B,
        for k=0:t,
            for h=0:k,
                if k+h==t,
                    target(t+1,k+1)=target(t+1,k+1)+nchoosek(k,h)*.6^h*.4^(k-h);
                elseif k+h==t-1,
                    target(t+1,k+1)=target(t+1,k+1)+.6*nchoosek(k,h)*.6^h*.4^(k-h);
                end,
            end,
        end,
    end
    err3=max(abs(P(:)-target(:)));
    assert(max([err1 err2 err3])<1e-8,'Analytical benchmark failed');
    writetable(table(["Deterministic";"Geometric";"Two-point"],[err1;err2;err3],'VariableNames',{'Law','MaxPMFError'}),fullfile(folder,'benchmarks.csv'));
    % Exact sensitivity and centered finite differences; boundary robustness.
    rows=[];
    curves=[];
    h=1e-3;
    bounds=[16 32 64 128];
    if strcmp(mode,'pilot'),
        bounds=[16 32];
    end
    for m=[1.6 1.8 1.9],
        for b=bounds,
            for q=[0 1 3 10 30]
                j=struct('mu',m,'q',0,'family','zipf','cut',Inf);
                base=gapPMF(j,max(L,b));
                body=(1:b-1)';
                mass=sum(base(body));
                f=bodyLaw(base,body,m,q,mass);
                g=zeros(size(f));
                g(body)=f(body).*(sum(f(body)./body)/mass-1./body);
                [S,dS]=responsePMF(f,g,L);
                Sp=responsePMF(bodyLaw(base,body,m,q+h,mass),zeros(size(f)),L);
                Sm=responsePMF(bodyLaw(base,body,m,q-h,mass),zeros(size(f)),L);
                z=polyfit(log10(x(fit)),S(x(fit)+1),1);
                d=polyfit(log10(x(fit)),dS(x(fit)+1),1);
                fd=polyfit(log10(x(fit)),(Sp(x(fit)+1)-Sm(x(fit)+1))/(2*h),1);
                rows(end+1,:)=[m b q z(1) d(1) fd(1) max(abs(dS-(Sp-Sm)/(2*h)))]; %#ok<AGROW>
                curves=[curves;[repmat([m b q],numel(x),1) x S(x+1) dS(x+1)]]; %#ok<AGROW>
            end,
        end,
    end
    W=array2table(rows,'VariableNames',{'Mu','Boundary','Q','Delta','Sensitivity','FiniteDifference','MaxEntropyDerivativeError'});
    writetable(W,fullfile(folder,'sensitivity.csv'));
    writetable(array2table(curves,'VariableNames',{'Mu','Boundary','Q','Ell','Entropy','Derivative'}),fullfile(folder,'sensitivity_curves.csv'));
    f=panel(2,3);
    for m=[1.6 1.8 1.9],
        nexttile;
        hold on;
        for b=bounds,
            z=W(W.Mu==m&W.Boundary==b,:);
            plot(z.Q,z.Delta,'o-','DisplayName',sprintf('Boundary %d',b));
        end;
        axesLabel('q','Fitted slope',sprintf('\\mu=%.1f',m));
    end;
    for m=[1.6 1.8 1.9],
        nexttile;
        hold on;
        z=W(W.Mu==m&W.Boundary==32,:);
        plot(z.Q,z.Sensitivity,'-','DisplayName','Analytic');
        plot(z.Q,z.FiniteDifference,'o','DisplayName','Finite difference');
        yline(0,':','HandleVisibility','off');
        axesLabel('q','d\delta/dq',sprintf('\\mu=%.1f',m));
    end;
    exportFig(f,fig,'Fig12_Sensitivity');
    % Expected pooled histogram via averaged forward recurrence; compare independent records at same N.
    % Short-record control using direct recursion; long records are handled in runV7.
    rows=[];
    for n=[2000 10000],
        if strcmp(mode,'pilot')&&n>2000,
            continue;
        end
        j=struct('mu',1.8,'q',0,'family','zipf','cut',Inf);
        p=gapPMF(j,n);
        u=zeros(n+1,1);
        u(1)=1;
        for t=1:n,
            u(t+1)=p(1:t)'*u(t:-1:1);
        end
        cumu=cumsum(u);
        [~,~,P]=responsePMF(p,zeros(size(p)),L);
        rng(master+200000+n,'twister');
        K=30;
        if strcmp(mode,'pilot'),
            K=8;
        end
        H=zeros(numel(x),K);
        for rep=1:K,
            jj=j;
            jj.N=n;
            [ev,~,~]=generate_v4(jj);
            Y=zeros(n+1,1);
            Y(ev+1)=1;
            Y=cumsum(Y);
            for i=1:numel(x),
                l=x(i);
                v=Y(1+l:end)-Y(1:end-l);
                cnt=accumarray(v+1,1);
                H(i,rep)=sum(ent(cnt/sum(cnt)));
            end,
        end
        for i=1:numel(x),
            l=x(i);
            a=n-l;
            h=zeros(l,1);
            for t=1:l,
                h(t)=p(t:t+a)'*cumu(a+1:-1:1)/(a+1);
            end
            pk=zeros(l+1,1);
            pk(1)=1-sum(h);
            for k=1:l,
                pk(k+1)=h'*P(l:-1:1,k);
            end;
            assert(abs(sum(pk)-1)<1e-7);
            rows(end+1,:)=[n l sum(ent(max(pk,0))) mean(H(i,:)) std(H(i,:)) K];
        end
    end
    Q=array2table(rows,'VariableNames',{'N','Ell','PooledTheory','MeanRecordEntropy','SD','Replicates'});
    writetable(Q,fullfile(folder,'pooled_aging.csv'));
    f=panel(1,2);
    for n=unique(Q.N)',
        nexttile;
        hold on;
        z=Q(Q.N==n,:);
        plot(log10(z.Ell),z.PooledTheory,'-','DisplayName','Entropy of expected histogram');
        errorbar(log10(z.Ell),z.MeanRecordEntropy,z.SD,'o','DisplayName','Mean record entropy');
        axesLabel('log_{10} ℓ','Entropy',sprintf('N=%d',n));
    end;
    exportFig(f,fig,'Fig13_PooledAging');
    % All-condition comparison and common-grid slope residuals.
    rows=[];
    for k=1:numel(V),
        v=V{k};
        ok=v.Ell>=20&v.Ell<=1000&isfinite(v.MC)&isfinite(v.Theory);
        if nnz(ok)<2,
            continue;
        end;
        a=polyfit(log10(v.Ell(ok)),v.Theory(ok),1);
        b=polyfit(log10(v.Ell(ok)),v.MC(ok),1);
        rows(end+1,:)=[k a(1) b(1) b(1)-a(1) nnz(ok)];
    end
    Z=array2table(rows,'VariableNames',{'Job','Theory','MC','Residual','LagCount'});
    writetable(Z,fullfile(folder,'slope_validation.csv'));
    f=panel(2,2);
    nexttile;
    hold on;
    for q=[0 10 30],
        j=struct('mu',1.6,'q',q,'family','matched','cut',Inf);
        p=gapPMF(j,4096);
        loglog(1:numel(p),p,'DisplayName',sprintf('q=%d',q));
    end;
    set(gca,'XScale','log','YScale','log');
    xline(32,':','HandleVisibility','off');
    axesLabel('\tau','P(\tau)','(a) Identical tails');
    nexttile;
    hold on;
    for fam={'zipf','matched'},
        ids=arrayfun(@(j)j.mu==1.6&&isinf(j.cut)&&strcmp(j.family,fam{1}),J);
        ks=find(ids);
        [qs,ix]=sort([J(ks).q]);
        ks=ks(ix);
        [ok,ix]=ismember(ks,Z.Job);
        plot(qs(ok),Z.Theory(ix(ok)),'-','DisplayName',[familyName(fam{1}) ' theory']);
        plot(qs(ok),Z.MC(ix(ok)),'o','DisplayName',[familyName(fam{1}) ' MC']);
    end;
    axesLabel('q','Fitted slope','(b) Opposite responses');
    nexttile;
    hold on;
    for fam={'zipf','matched'},
        k=findJob(J,1.6,30,fam{1},Inf);
        plot(log10(ell(2:end)),R{k}.Local(2:end,1),'DisplayName',familyName(fam{1}));
    end;
    axesLabel('log_{10} ℓ','Local \delta','(c) Crossover');
    nexttile;
    hold on;
    plot(Z.Theory,Z.MC,'o','DisplayName','Conditions');
    lo=min([Z.Theory;Z.MC]);
    hi=max([Z.Theory;Z.MC]);
    plot([lo hi],[lo hi],'k--','DisplayName','Identity');
    axis square;
    xlim([lo-.02 hi+.02]);
    ylim([lo-.02 hi+.02]);
    axesLabel('Theory','Monte Carlo',sprintf('(d) RMSE %.4g',sqrt(mean(Z.Residual.^2))));
    exportFig(f,fig,'Fig14_CentralResult');
    % Valid counts and independent-realization uncertainty (normal approximation, not paired).
    for run=3:4,
        if run==3,
            T=T3;
        else,
            T=T4;
        end;
        [G,K]=findgroups(T(:,{'Stage','Mu','Q','N','Cutoff','Family','Method'}));
        K.Total=splitapply(@numel,T.Delta,G);
        K.Valid=splitapply(@(z)sum(isfinite(z)),T.Delta,G);
        K.Mean=splitapply(@(z)mean(z,'omitnan'),T.Delta,G);
        K.SD=splitapply(@(z)std(z,'omitnan'),T.Delta,G);
        K.SE=K.SD./sqrt(K.Valid);
        K.SE(K.Valid<2)=NaN;
        K.Lower95=K.Mean-1.96*K.SE;
        K.Upper95=K.Mean+1.96*K.SE;
        writetable(K,fullfile(folder,sprintf('valid_counts_V%d.csv',run)));
    end
end

function runFitRobustness(root,fig,mode,report)
    % All regressions use the same integer-lag entropy, without interpolation.
    folder=fullfile(root,'FinalChecks');
    L=4096;
    bounds=[16 32 64 128];
    qs=[0 1 3 10 30];
    mus=[1.6 1.8 1.9];
    cuts=[Inf 250000];
    if strcmp(mode,'pilot'),
        L=1000;
        bounds=[16 32];
        cuts=Inf;
    end
    jobs=struct('mu',{},'q',{},'family',{},'cut',{},'boundary',{});
    for m=mus,
        for cut=cuts,
            for q=qs
                jobs(end+1)=struct('mu',m,'q',q,'family','zipf','cut',cut,'boundary',0);
                for b=bounds,
                    jobs(end+1)=struct('mu',m,'q',q,'family','matched','cut',cut,'boundary',b);
                end
            end,
        end,
    end
    R=cell(numel(jobs),1);
    pending=1:numel(jobs);
    completed=0;
    report('Starting fresh robustness curves');
    useParallel=false;
    try,
        useParallel=~isempty(gcp('nocreate'));
    catch,
    end
    if useParallel && ~isempty(pending)
        dq=parallel.pool.DataQueue;
        afterEach(dq,@advance);
        jj=jobs(pending);
        ids=pending;
        out=cell(numel(ids),1);
        parfor i=1:numel(ids),
            out{i}=fitCurveJob(jj(i),L);
            send(dq,1);
        end
        R(pending)=out;
    else
        for k=pending,
            R{k}=fitCurveJob(jobs(k),L);
            advance(1);
        end
    end
    names=["Integer" "Geometric 1.05" "Geometric 1.10" "Geometric 1.20" "Geometric 1.50" "Integer log-weighted"];
    low=[5 10 20 50 100];
    high=[100 300 1000 2000 4000];
    high=high(high<=L);
    rows=cell(numel(jobs),1);
    for k=1:numel(jobs)
        j=jobs(k);
        S=R{k};
        v=[];
        labels=strings(0,1);
        for a=low,
            for b=high,
                if b<=a,
                    continue;
                end
                for g=1:6
                    if g==1||g==6,
                        x=(a:b)';
                    else,
                        rat=[1.05 1.10 1.20 1.50];
                        r=rat(g-1);
                        x=unique(floor(r.^(1:ceil(log(L)/log(r)))))';
                        x=x(x>=a&x<=b);
                    end
                    if numel(x)<3,
                        continue;
                    end
                    xx=log10(x);
                    yy=S(x+1);
                    w=ones(size(x));
                    if g==6,
                        edges=[log10(a);(xx(1:end-1)+xx(2:end))/2;log10(b)];
                        w=diff(edges);
                    end
                    xm=sum(w.*xx)/sum(w);
                    ym=sum(w.*yy)/sum(w);
                    d=sum(w.*(xx-xm).*(yy-ym))/sum(w.*(xx-xm).^2);
                    v(end+1,:)=[k j.mu j.q j.cut j.boundary a b g numel(x) min(x) max(x) d];
                    labels(end+1,1)=string(j.family); %#ok<AGROW>
                end,
            end,
        end
        rows{k}=array2table(v,'VariableNames',{'Job','Mu','Q','Cutoff','Boundary','FitMin','FitMax','GridID','LagCount','ActualMin','ActualMax','Delta'});
        rows{k}.Family=labels;
        rows{k}.Grid=reshape(names(rows{k}.GridID),[],1);
    end
    T=vertcat(rows{:});
    writetable(T,fullfile(folder,'fit_grid_sensitivity.csv'));
    save(fullfile(folder,'integer_entropy.mat'),'R','jobs','L','-v7.3');
    % Endpoint contrasts within each family and identical fitting configuration.
    keys={'Mu','Cutoff','Boundary','FitMin','FitMax','GridID','Family'};
    A=T(T.Q==0,[keys {'Delta'}]);
    B=T(T.Q==30,[keys {'Delta'}]);
    A.Properties.VariableNames{end}='Delta0';
    B.Properties.VariableNames{end}='Delta30';
    D=innerjoin(A,B,'Keys',keys);
    D.Change=D.Delta30-D.Delta0;
    writetable(D,fullfile(folder,'fit_endpoint_contrasts.csv'));
    % Directly compare opposite endpoint responses, not q as a physical common parameter.
    keys2={'Mu','Cutoff','FitMin','FitMax','GridID'};
    A=D(D.Family=="zipf",[keys2 {'Change'}]);
    A.Properties.VariableNames{end}='ZipfChange';
    B=D(D.Family=="matched",[keys2 {'Boundary','Change'}]);
    B.Properties.VariableNames{end}='MatchedChange';
    E=innerjoin(B,A,'Keys',keys2);
    E.Opposite=E.ZipfChange.*E.MatchedChange<0;
    writetable(E,fullfile(folder,'joint_robustness.csv'));
    f=panel(1,2);
    nexttile;
    hold on;
    for q=[0 30],
        z=T(T.Mu==1.6&T.Boundary==32&isinf(T.Cutoff)&T.Q==q&T.FitMin==20&T.FitMax==1000,:);
        [~,ix]=sort(z.GridID);
        plot(z.GridID(ix),z.Delta(ix),'o-','DisplayName',sprintf('q=%g',q));
    end;
    yline(.6,':','HandleVisibility','off');
    xticks(1:6);
    xticklabels({'Integer','1.05','1.10','1.20','1.50','Log weighted'});
    xtickangle(30);
    axesLabel('Lag grid','Fitted \delta','(a) Grid sensitivity');
    nexttile;
    z=T(T.Mu==1.6&T.Boundary==32&isinf(T.Cutoff)&T.Q==30&T.GridID==4,:);
    M=nan(numel(low),numel(high));
    for i=1:height(z),
        M(low==z.FitMin(i),high==z.FitMax(i))=z.Delta(i);
    end;
    imagesc(M,'AlphaData',isfinite(M));
    set(gca,'YDir','normal','XTick',1:numel(high),'XTickLabel',string(high),'YTick',1:numel(low),'YTickLabel',string(low));
    colorbar;
    xlabel('Maximum lag');
    ylabel('Minimum lag');
    title('(b) Fit interval sensitivity');
    exportFig(f,fig,'Fig15_FitSensitivity');
    f=panel(1,3);
    for m=mus,
        nexttile;
        hold on;
        for b=bounds,
            z=E(E.Mu==m&E.Boundary==b&isinf(E.Cutoff)&E.FitMin==20&E.FitMax==1000,:);
            [~,ix]=sort(z.GridID);
            plot(z.GridID(ix),z.MatchedChange(ix),'o-','DisplayName',sprintf('Matched %d',b));
        end;
        z=E(E.Mu==m&E.Boundary==32&isinf(E.Cutoff)&E.FitMin==20&E.FitMax==1000,:);
        [~,ix]=sort(z.GridID);
        plot(z.GridID(ix),z.ZipfChange(ix),'k--','DisplayName','Zipf');
        yline(0,':','HandleVisibility','off');
        xticks(1:6);
        xticklabels({'Int','1.05','1.10','1.20','1.50','Log wt'});
        xtickangle(30);
        axesLabel('Lag grid','\delta(q=30)-\delta(q=0)',sprintf('\\mu=%.1f',m));
    end;
    exportFig(f,fig,'Fig16_JointRobustness');
    function advance(~),
        completed=completed+1;
        report(sprintf('Fit robustness: %d/%d curves',completed,numel(jobs)));
    end
end

function S=fitCurveJob(j,L)
    % FFT renewal convolution at every integer lag; no Monte Carlo or interpolation.
    if strcmp(j.family,'matched'),
        base=j;
        base.family='zipf';
        base.q=0;
        p=gapPMF(base,L);
        body=(1:j.boundary-1)';
        p=bodyLaw(p,body,j.mu,j.q,sum(p(body)));
    else,
        p=gapPMF(j,L);
    end
    f=[0;p];
    v=max(0,1-cumsum(f));
    S=ent(v);
    mass=v;
    nfft=2^nextpow2(2*L+1);
    F=fft(f,nfft);
    for n=1:L,
        w=real(ifft(fft(v,nfft).*F));
        v=max(0,w(1:L+1));
        v(1:n)=0;
        S=S+ent(v);
        mass=mass+v;
        if max(abs(1-mass))<1e-11,
            break;
        end,
    end
    assert(max(abs(mass-1))<1e-7,'Integer-grid renewal mass check failed');
end

function f=bodyLaw(base,body,m,q,mass)
    f=base;
    w=body.^(-m).*exp(-q./body);
    f(body)=mass*w/sum(w);
end

function [S,dS,P]=responsePMF(p,g,L)
    % Direct finite convolution and its derivative; no probability renormalization.
    f=[0;p(1:L)];
    g=[0;g(1:L)];
    v=1-cumsum(f);
    dv=-cumsum(g);
    S=zeros(L+1,1);
    dS=S;
    P=zeros(L+1,L+1);
    for k=0:L
        P(:,k+1)=v;
        ok=v>0;
        S=S+ent(v);
        dS(ok)=dS(ok)-dv(ok).*log10(v(ok));
        if k==L,
            break;
        end
        w=conv(v,f);
        dw=conv(dv,f)+conv(v,g);
        v=w(1:L+1);
        dv=dw(1:L+1);
    end
    assert(max(abs(sum(P,2)-1))<1e-8,'Direct convolution mass failure');
end


function organizePublication(root,out,mode)
    % Keep the original exports and copy figures into manuscript order.
    % All inputs are generated during the current run.
    main=fullfile(out,'Main');
    supp=fullfile(out,'Supplementary');
    if ~isfolder(main),
        mkdir(main);
    end;
    if ~isfolder(supp),
        mkdir(supp);
    end
    wb=[];
    if strcmp(mode,'archive'),
        try,
            wb=waitbar(0,'Organizing publication figures');
        catch,
        end,
    end
    cleanup=onCleanup(@()closeBar(wb)); %#ok<NASGU>
    t0=tic;
    map={
    'Fig14_CentralResult',
    'Main',
    'Fig01_CentralResult';
    'Fig01_Entropy',
    'Main',
    'Fig02_Entropy';
    'Fig02_Sampling',
    'Main',
    'Fig03_Sampling';
    'Fig15_FitSensitivity',
    'Main',
    'Fig05_FitSensitivity';
    'Fig08_DiffusionRules',
    'Main',
    'Fig07_DiffusionRules';
    'Fig03_Distributions',
    'Supplementary',
    'FigS01_Distributions';
    'Fig04_MatchedTail',
    'Supplementary',
    'FigS02_MatchedTail';
    'Fig09_ExactTheory',
    'Supplementary',
    'FigS03_ExactTheory';
    'Fig10_TheoryValidation',
    'Supplementary',
    'FigS04_TheoryValidation';
    'Fig16_JointRobustness',
    'Supplementary',
    'FigS05_JointRobustness';
    'Fig05_Convergence',
    'Supplementary',
    'FigS06_Convergence';
    'Fig07_ZeroEntropy',
    'Supplementary',
    'FigS07_ZeroEntropy';
    'Supp01_Diagnostics',
    'Supplementary',
    'FigS08_Diagnostics';
    'Fig06_Aging',
    'Main',
    'Fig06_Aging';
    'Fig13_PooledAging',
    'Supplementary',
    'FigS09_PooledAging'};
    for i=1:size(map,1)
        for ext={'.pdf','.jpg','.png','.fig'}
            src=fullfile(root,'Figures',[map{i,1} ext{1}]);
            assert(isfile(src),'Missing figure: %s',src);
            copyfile(src,fullfile(out,map{i,2},[map{i,3} ext{1}]),'f');
        end
        publicationProgress(wb,t0,i,size(map,1)+1);
    end
    % Refit current-run entropy and analytic derivative curves on the primary grid.
    tab=fullfile(out,'Tables');
    if ~isfolder(tab),
        mkdir(tab);
    end
    folder=fullfile(root,'FinalChecks');
    C=readtable(fullfile(folder,'sensitivity_curves.csv'));
    W=readtable(fullfile(folder,'sensitivity.csv'));
    grid=primaryGrid(max(C.Ell));
    for i=1:height(W)
        z=C(C.Mu==W.Mu(i)&C.Boundary==W.Boundary(i)&C.Q==W.Q(i),:);
        [ok,ix]=ismember(grid,z.Ell);
        assert(all(ok),'Missing primary sensitivity lags');
        a=polyfit(log10(grid),z.Entropy(ix),1);
        d=polyfit(log10(grid),z.Derivative(ix),1);
        W.Delta(i)=a(1);
        W.Sensitivity(i)=d(1);
        % Recompute centered finite differences on the identical grid.
        m=W.Mu(i);
        b=W.Boundary(i);
        q=W.Q(i);
        L=max(grid);
        h=1e-3;
        j=struct('mu',m,'q',0,'family','zipf','cut',Inf);
        base=gapPMF(j,max(L,b));
        body=(1:b-1)';
        mass=sum(base(body));
        Sp=responsePMF(bodyLaw(base,body,m,q+h,mass),zeros(size(base)),L);
        Sm=responsePMF(bodyLaw(base,body,m,q-h,mass),zeros(size(base)),L);
        d=polyfit(log10(grid),(Sp(grid+1)-Sm(grid+1))/(2*h),1);
        W.FiniteDifference(i)=d(1);
    end
    W.LagCount=repmat(numel(grid),height(W),1);
    W.ActualMin=repmat(min(grid),height(W),1);
    W.ActualMax=repmat(max(grid),height(W),1);
    W.SlopeDerivativeError=abs(W.Sensitivity-W.FiniteDifference);
    writetable(W,fullfile(tab,'primary_sensitivity.csv'));
    f=panel(2,3);
    for m=[1.6 1.8 1.9],
        nexttile;
        hold on;
        for b=unique(W.Boundary)',
            z=sortrows(W(W.Mu==m&W.Boundary==b,:),'Q');
            plot(z.Q,z.Delta,'o-','DisplayName',sprintf('Boundary %d',b));
        end;
        axesLabel('q','Fitted slope',sprintf('\\mu=%.1f',m));
    end;
    for m=[1.6 1.8 1.9],
        nexttile;
        hold on;
        z=sortrows(W(W.Mu==m&W.Boundary==32,:),'Q');
        plot(z.Q,z.Sensitivity,'-','DisplayName','Analytic');
        plot(z.Q,z.FiniteDifference,'o','DisplayName','Finite difference');
        yline(0,':','HandleVisibility','off');
        axesLabel('q','d\delta/dq',sprintf('\\mu=%.1f',m));
    end;
    exportFig(f,main,'Fig04_Sensitivity');
    map(end+1,:)={'sensitivity_curves.csv + primary refit','Main','Fig04_Sensitivity'};
    D=readtable(fullfile(folder,'fit_endpoint_contrasts.csv'),'TextType','string');
    D=D(D.FitMin==20&D.FitMax==1000&D.GridID==4,:);
    writetable(D,fullfile(tab,'primary_endpoint_contrasts.csv'));
    E=readtable(fullfile(folder,'joint_robustness.csv'));
    P=E(E.FitMin==20&E.FitMax==1000&E.GridID==4,:);
    writetable(P,fullfile(tab,'primary_reversal.csv'));
    [G,K]=findgroups(E(:,{'Mu','Boundary','Cutoff'}));
    K.OppositeCount=splitapply(@sum,double(E.Opposite),G);
    K.Total=splitapply(@numel,E.Opposite,G);
    K.Fraction=K.OppositeCount./K.Total;
    writetable(K,fullfile(tab,'supplementary_reversal_counts.csv'));
    copyfile(fullfile(folder,'slope_validation.csv'),fullfile(tab,'primary_theory_validation.csv'),'f');
    writetable(table(grid,'VariableNames',{'Lag'}),fullfile(tab,'primary_lags.csv'));
    M=cell2table(map,'VariableNames',{'OriginalFigure','Section','PublicationName'});
    M=sortrows(M,{'Section','PublicationName'});
    writetable(M,fullfile(out,'figure_manifest.csv'));
    publicationProgress(wb,t0,size(map,1),size(map,1));
end

function x=primaryGrid(L)
    x=unique(floor(1.2.^(1:ceil(log(max(L,1000))/log(1.2)))))';
    x=x(x>=20 & x<=min(1000,L));
end

function publicationProgress(w,t0,k,n)
    if isempty(w)||~isscalar(w)||~isgraphics(w,'figure'),
        return;
    end
    elapsed=toc(t0);
    eta=max(0,elapsed/max(k,1)*(n-k));
    try
        waitbar(k/n,w,sprintf('Publication figures: %.1f%% (%d/%d)\nElapsed %s | ETA %s | Finish %s',100*k/n,k,n,char(duration(0,0,elapsed)),char(duration(0,0,eta)),datestr(now+eta/86400)));
    catch
        % Progress display is optional; never interrupt publication exports.
    end
end

function [delta,S,local,p0,nUsed,fractionalDelta]=MDEAp(events,N,ell,C,rule)
    % Direct event-index DEA, base-10 entropy and base-10 scale.
    % Window convention: displacement counts events in (t,t+l].
    % A/B all starts; C/D genuine event starts, excluding initialization.
    % Adapted from MDEAcorrected.m: integer displacement histograms,
    % base-10 entropy, valid endpoint inclusion, legitimate zeros retained in C.
    % Time origin is 0; N is the last observed time (N+1 trajectory samples).
    % A/C retain zero; B/D condition on nonzero. No stripes or detection.
    events=double(events(:));
    assert(all(isfinite(events) & events==floor(events) & events>=1 & events<=N) && all(diff(events)>0),'Invalid event indices');
    Y=zeros(N+1,1);
    Y(1)=1;
    if rule==1,
        Y(events+1)=1;
    else,
        Y(events+1)=2*(rand(numel(events),1)<.5)-1;
    end
    Y=cumsum(Y);
    L=numel(ell);
    S=nan(L,4);
    local=S;
    p0=S;
    nUsed=zeros(L,4);
    for i=1:L
        l=ell(i);
        maxStart=N-l;
        for a=1:2
            if a==1,
                t=(0:maxStart)';
            else,
                t=events(events<=maxStart);
            end
            if numel(t)>C.maxStarts,
                t=t(round(linspace(1,numel(t),C.maxStarts)));
            end
            d=double(Y(t+l+1)-Y(t+1));
            if isempty(d),
                continue;
            end
            edges=(min(d)-0.5):(max(d)+0.5);
            h=histcounts(d,edges);
            z=sum(d==0);
            total=sum(h);
            cols=2*a-1:2*a;
            p0(i,cols)=z/total;
            nUsed(i,cols)=[total total-z];
            for b=1:2
                hh=h;
                if b==2 && min(d)<=0 && max(d)>=0,
                    hh(1-min(d))=0;
                end;
                hh=hh(hh>0);
                nn=sum(hh);
                if nn>=C.minCount,
                    p=hh/nn;
                    S(i,cols(b))=-sum(p.*log10(p));
                end
            end
        end
    end
    x=log10(ell);
    delta=nan(1,4);
    fractionalDelta=nan(1,4);
    % Original fractional-index fit uses repeated small integer lags. Restore
    % their multiplicity for this diagnostic; local slopes use unique lags.
    raw=floor(1.2.^(1:(floor(log(N)/log(1.2))-5)));
    [~,map]=ismember(raw,ell);
    first=max(1,round(C.ST*numel(raw)));
    last=min(numel(raw),round(C.EN*numel(raw)));
    for a=1:4
        ix=map(first:last);
        ix=ix(ix>0);
        ix=ix(isfinite(S(ix,a)));
        if numel(unique(ix))>=2,
            pp=polyfit(x(ix),S(ix,a),1);
            fractionalDelta(a)=pp(1);
        end
        for i=1:L
            ix=max(1,i-C.localHalf):min(L,i+C.localHalf);
            ix=ix(isfinite(S(ix,a)));
            if numel(ix)>=3,
                p=polyfit(x(ix),S(ix,a),1);
                local(i,a)=p(1);
            end
        end
        ix=x>=C.fit(1)&x<=C.fit(2)&isfinite(local(:,a));
        if sum(ix)>=3,
            delta(a)=mean(local(ix,a));
        end
    end
end

function runV7(root,T,U,mode,report)
    % Long-record expected pooled histogram and asymptotic sign diagnostics.
    folder=fullfile(root,'V7Theory');
    mkdir(folder);
    pub=fullfile(root,'Publication','Supplementary');
    ns=unique(T.N(T.Stage==2 & T.Mu==1.8 & T.Q==0 & isinf(T.Cutoff)))';
    x=primaryGrid(1000);
    x=unique([1;2;5;10;x;1000]);
    L=max(x);
    j=struct('mu',1.8,'q',0,'family','zipf','cut',Inf);
    [~,~,P]=responsePMF(gapPMF(j,L),zeros(L,1),L);
    % Compute renewal mass once at the largest record length; reuse prefixes
    % only within this run. Formal power series inverse of 1-F(z).
    report(0,40,'V7: renewal mass by FFT');
    p=gapPMF(j,max(ns));
    psi=[1;1-cumsum(p)];
    u=renewalInverse(p,@(msg)report(0,40,msg));
    clear p
    assert(all(isfinite(u))&&min(u)>-1e-8,'Invalid renewal mass');
    u=max(u,0);
    cu=cumsum(u);
    % Independent direct recursion and forward-recurrence identity check.
    p0=gapPMF(j,64);
    v=zeros(65,1);
    v(1)=1;
    for t=1:64,
        v(t+1)=p0(1:t)'*v(t:-1:1);
    end
    assert(max(abs(v-u(1:65)))<1e-8,'FFT renewal inversion benchmark failed');
    for M=[10 30],
        for ss=1:5
            a=u(1:M+1)'*(psi(ss)-psi(M+ss+1:-1:ss+1));
            b=cu(M+1)*psi(ss)-1+u(M+2:M+ss+1)'*psi(ss:-1:1);
            assert(abs(a-b)<1e-8,'Pooled recurrence identity failed');
        end,
    end
    rows=[];
    slopes=[];
    for n=ns
        report(1+find(ns==n,1),40,sprintf('V7: pooled Method A N=%g',n));
        ids=select(T,2,1.8,0,n,Inf,'zipf',1);
        [xx,mc,sd,nv]=curve(U,ids,1,'Entropy');
        [~,mz]=curve(U,ids,1,'Pzero');
        % Use actual common MC lags; include no interpolated Monte Carlo values.
        z=x(ismember(x,xx));
        S=nan(size(z));
        Z=S;
        MC=S;
        SE=S;
        SD=S;
        NN=S;
        MZ=S;
        for i=1:numel(z)
            l=z(i);
            M=n-l;
            h=zeros(l,1);
            for ss=1:l
                h(ss)=(cu(M+1)*psi(ss)-1+u(M+2:M+ss+1)'*psi(ss:-1:1))/(M+1);
            end
            assert(min(h)>-1e-9 && sum(h)<1+1e-8,'Invalid pooled forward recurrence');
            h=max(h,0);
            pk=[1-sum(h); P(l:-1:1,1:l)'*h];
            assert(abs(sum(pk)-1)<1e-7 && min(pk)>-1e-8,'Pooled PMF mass failure');
            S(i)=sum(ent(max(pk,0)));
            Z(i)=pk(1);
            ii=find(xx==l,1);
            MC(i)=mc(ii);
            SD(i)=sd(ii);
            NN(i)=nv(ii);
            MZ(i)=mz(ii);
            if NN(i)>1,
                SE(i)=SD(i)/sqrt(NN(i));
            end
        end
        rows=[rows;[repmat(n,numel(z),1) z S MC S-MC SD SE NN Z MZ]]; %#ok<AGROW>
        ok=ismember(z,primaryGrid(1000))&isfinite(MC);
        if nnz(ok)>=3,
            a=polyfit(log10(z(ok)),S(ok),1);
            b=polyfit(log10(z(ok)),MC(ok),1);
            slopes(end+1,:)=[n a(1) b(1) a(1)-b(1) nnz(ok)];
        end %#ok<AGROW>
    end
    clear u cu psi
    Q=array2table(rows,'VariableNames',{'N','Ell','EntropyExpectedHistogram','MeanRecordEntropy','EntropyGap','SD','SE','ValidN','TheoryPzero','MCPzero'});
    writetable(Q,fullfile(folder,'long_pooled_aging.csv'));
    W=array2table(slopes,'VariableNames',{'N','PooledSlope','MeanRecordSlope','SlopeDifference','LagCount'});
    writetable(W,fullfile(folder,'long_pooled_slopes.csv'));
    f=panel(2,2);
    nexttile;
    hold on;
    for n=ns,
        z=Q(Q.N==n,:);
        h=plot(log10(z.Ell),z.EntropyExpectedHistogram,'DisplayName',sprintf('N=%g',n));
        plot(log10(z.Ell),z.MeanRecordEntropy,'--','Color',h.Color,'HandleVisibility','off');
    end;
    axesLabel('log_{10} ℓ','Entropy','(a) Expected histogram (solid), MC (dashed)');
    nexttile;
    hold on;
    for n=ns,
        z=Q(Q.N==n,:);
        plot(log10(z.Ell),z.EntropyGap,'DisplayName',sprintf('N=%g',n));
    end;
    yline(0,':','HandleVisibility','off');
    axesLabel('log_{10} ℓ','Entropy gap','(b) Jensen gap estimate');
    nexttile;
    hold on;
    for n=ns,
        z=Q(Q.N==n,:);
        h=plot(log10(z.Ell),z.TheoryPzero,'DisplayName',sprintf('N=%g',n));
        plot(log10(z.Ell),z.MCPzero,'--','Color',h.Color,'HandleVisibility','off');
    end;
    axesLabel('log_{10} ℓ','Zero probability','(c) Theory (solid), MC (dashed)');
    nexttile;
    hold on;
    semilogx(W.N,W.PooledSlope,'o-','DisplayName','Expected histogram');
    semilogx(W.N,W.MeanRecordSlope,'s--','DisplayName','Mean record entropy');
    set(gca,'XScale','log');
    axesLabel('N','Fitted slope','(d) No slope ordering implied');
    exportFig(f,pub,'FigS11_LongPooledAging');
    % Large-lag sign test, untruncated only. No assumption that heuristic is exact.
    L=16384;
    if strcmp(mode,'pilot'),
        L=2048;
    end
    jobs=struct('mu',{},'q',{},'family',{},'cut',{},'boundary',{});
    for m=[1.6 1.8 1.9],
        for q=[0 1 3 10 30],
            for fam={'zipf','matched'},
                jobs(end+1)=struct('mu',m,'q',q,'family',fam{1},'cut',Inf,'boundary',32);
            end,
        end,
    end
    R=cell(numel(jobs),1);
    done=0;
    useParallel=false;
    try,
        useParallel=~isempty(gcp('nocreate'));
    catch,
    end
    if useParallel
        dq=parallel.pool.DataQueue;
        afterEach(dq,@advance);
        parfor k=1:numel(jobs),
            R{k}=signJob(jobs(k),L);
            send(dq,1);
        end
    else
        for k=1:numel(jobs),
            R{k}=signJob(jobs(k),L);
            advance(1);
        end
    end
    Z=vertcat(R{:});
    writetable(Z,fullfile(folder,'large_lag_sign.csv'));
    [G,K]=findgroups(Z(:,{'Mu','Q','Family'}));
    K.C=splitapply(@(v)v(1),Z.C,G);
    K.D=splitapply(@(v)v(1),Z.D,G);
    K.Crossover=splitapply(@(v)v(1),Z.Crossover,G);
    K.Eligible=splitapply(@sum,double(Z.Eligible),G);
    K.Agree=splitapply(@sum,double(Z.Agree & Z.Eligible),G);
    K.Disagree=K.Eligible-K.Agree;
    writetable(K,fullfile(folder,'large_lag_summary.csv'));
    f=panel(2,3);
    for m=[1.6 1.8 1.9],
        nexttile;
        hold on;
        for fam={'zipf','matched'},
            for q=[0 10 30],
                z=Z(Z.Mu==m&Z.Q==q&Z.Family==string(fam{1}),:);
                h=plot(log10(z.Ell),z.LocalDelta,'DisplayName',sprintf('%s q=%g',fam{1},q));
                plot(log10(z.Ell),z.Heuristic,'--','Color',h.Color,'HandleVisibility','off');
            end,
        end;
        yline(m-1,':','HandleVisibility','off');
        axesLabel('log_{10} ℓ','Local \delta',sprintf('\\mu=%.1f',m));
    end
    for m=[1.6 1.8 1.9],
        nexttile;
        hold on;
        for fam={'zipf','matched'},
            for q=[0 10 30],
                z=Z(Z.Mu==m&Z.Q==q&Z.Family==string(fam{1}),:);
                ok=isfinite(z.Crossover)&z.Crossover>0;
                plot(log10(z.Ell(ok)./z.Crossover(ok)),z.LocalDelta(ok)-(m-1),'DisplayName',sprintf('%s q=%g',fam{1},q));
            end,
        end;
        yline(0,':','HandleVisibility','off');
        xline(1,':','HandleVisibility','off');
        axesLabel('log_{10}(ℓ / t_*)','\delta - (\mu-1)',sprintf('\\mu=%.1f',m));
    end;
    exportFig(f,pub,'FigS12_LargeLagCrossover');
    M=readtable(fullfile(root,'Publication','figure_manifest.csv'),'TextType','string');
    M=[M;table(["V7 long pooled aging";"V7 sign and crossover"],["Supplementary";"Supplementary"],["FigS11_LongPooledAging";"FigS12_LargeLagCrossover"],'VariableNames',M.Properties.VariableNames)];
    writetable(M,fullfile(root,'Publication','figure_manifest.csv'));
    function advance(~),
        done=done+1;
        report(9+done,40,sprintf('V7 large-lag theory %d/%d',done,numel(jobs)));
    end
end

function u=renewalInverse(p,report)
    % Newton doubling with explicit column FFTs, including the scalar first step.
    % Cyclic aliasing affects only the already-known low coefficients.
    p=p(:);
    N=numel(p)+1;
    u=ones(1,1);
    while numel(u)<N
        k=numel(u);
        n=min(2*k,N);
        m=2^nextpow2(n);
        a=[1;-p(1:n-1)];
        U=fft(u(:),m,1);
        A=fft(a,m,1);
        clear a
        assert(isequal(size(A),size(U)),'FFT shape mismatch');
        A=A.*U;
        v=real(ifft(A,[],1));
        clear A
        % Low coefficients of (1-F)*U are exactly [1,0,...,0].
        % Only coefficients k through n-1 are needed for the Newton correction.
        v(1:k)=0;
        v(n+1:end)=0;
        V=fft(v,m,1);
        clear v
        V=V.*U;
        clear U
        w=real(ifft(V,[],1));
        clear V
        u=[u(:);-w(k+1:n)];
        clear w
        report(sprintf('V7 FFT renewal mass %d/%d',n,N));
    end
end

function T=signJob(j,L)
    % Hurwitz zeta via Euler-Maclaurin, including exponent in (0,1).
    a=1+j.q;
    if strcmp(j.family,'matched'),
        a=1;
    end
    z=hzV7(j.mu,a);
    C=-gamma(1-j.mu)/z;
    D=hzV7(j.mu-1,a)/z-(a-1);
    if strcmp(j.family,'matched'),
        b=(1:31)';
        base=b.^(-j.mu)/z;
        w=base.*exp(-j.q./b);
        w=w/sum(w)*sum(base);
        D=D+sum(b.*(w-base));
    end
    alpha=j.mu-1;
    tstar=abs(D/C)^(1/(1-alpha));
    S=fitCurveJob(j,L);
    x=unique(floor(1.2.^(1:floor(log(L)/log(1.2)))))';
    x=x(x>=1);
    d=nan(size(x));
    for i=1:numel(x),
        ix=max(1,i-2):min(numel(x),i+2);
        if numel(ix)>=3,
            b=polyfit(log10(x(ix)),S(x(ix)+1),1);
            d(i)=b(1);
        end,
    end
    % Eligibility requires entire local regression window beyond 10 crossover scales,
    % and lag >=100 to avoid microscopic effects. Threshold is diagnostic, not proof.
    lo=x(max(1,(1:numel(x))'-2));
    eligible=lo>=max(100,10*tstar)&isfinite(d)&abs(D/C)>1e-12;
    agree=sign(d-alpha)==sign(D/C);
    h=alpha+(1-alpha)*(D/C)*x.^(-(1-alpha));
    n=numel(x);
    T=table(repmat(j.mu,n,1),repmat(j.q,n,1),repmat(string(j.family),n,1),x,repmat(C,n,1),repmat(D,n,1),repmat(tstar,n,1),d,h,eligible,agree,'VariableNames',{'Mu','Q','Family','Ell','C','D','Crossover','LocalDelta','Heuristic','Eligible','Agree'});
end

function z=hzV7(s,a)
    n=100000;
    x=a+n;
    z=sum((a+(0:n-1)').^(-s))+x^(1-s)/(s-1)+.5*x^(-s)+s/12*x^(-s-1)-s*(s+1)*(s+2)/720*x^(-s-3);
end
